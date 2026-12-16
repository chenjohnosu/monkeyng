"""Tests for the job store: limits, queue order, outcomes, deletion and recovery."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from webapp.jobs import Job, JobStore, LimitError, Limits, NewJob

NEW = NewJob(
    owner_id="u1",
    owner_name="Ann",
    preset="quick",
    kb_name="Interviews",
    research_question="",
    topic="",
    uses_gpu=True,
    documents=1,
    characters=10,
)


def _add(store: JobStore, new: NewJob = NEW) -> Job:
    with store.staging() as staged:
        (staged / "doc.txt").write_text("text", encoding="utf-8")
        return store.create(new, staged)


def test_create_moves_the_documents_and_numbers_jobs(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    first = _add(store)
    second = _add(store, replace(NEW, owner_id="u2", uses_gpu=False))
    assert (first.label, first.state, second.label) == ("J0001", "waiting", "J0002")
    assert (store.folder(1) / "input" / "doc.txt").read_text(encoding="utf-8") == "text"
    assert not list((tmp_path / "incoming").iterdir())
    assert [j.number for j in store.queue()] == [1, 2]
    assert [j.number for j in store.list_jobs()] == [2, 1]
    assert [j.number for j in store.list_jobs("u1")] == [1]
    gpu, other = store.next_waiting(True), store.next_waiting(False)
    assert gpu is not None and other is not None
    assert (gpu.number, other.number) == (1, 2)


def test_abandoned_submissions_leave_nothing(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    with pytest.raises(RuntimeError), store.staging() as staged:
        (staged / "doc.txt").write_text("text", encoding="utf-8")
        raise RuntimeError("stopped")
    assert not list((tmp_path / "incoming").iterdir())
    assert store.list_jobs() == []


def test_limits_per_user_and_for_the_queue(tmp_path: Path) -> None:
    store = JobStore(tmp_path, Limits(max_active_per_user=2, max_waiting=3))
    _add(store)
    _add(store)
    with pytest.raises(LimitError, match="already have 2 jobs"):
        _add(store)
    _add(store, replace(NEW, owner_id="u2"))
    with pytest.raises(LimitError, match="queue is full"):
        _add(store, replace(NEW, owner_id="u3"))
    store.mark_running(1)  # running jobs count for the user, not for the queue
    with pytest.raises(LimitError, match="already have 2 jobs"):
        store.check_limits("u1")
    store.check_limits("u3")


def test_outcomes_drop_the_copied_documents(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    _add(store)
    store.mark_running(1)
    (store.folder(1) / "output").mkdir()
    store.mark_done(1, stem="S", failed_steps=["Quotes"])
    done = store.get(1)
    assert done is not None
    assert (done.state, done.stem, done.failed_steps) == ("done", "S", ("Quotes",))
    assert done.started_at and done.finished_at
    assert [p.name for p in store.folder(1).iterdir()] == ["output"]

    _add(store)
    store.mark_ended(2, "failed", "It broke.", "TRACEBACK")
    failed = store.get(2)
    assert failed is not None
    assert (failed.state, failed.message) == ("failed", "It broke.")
    assert [p.name for p in store.folder(2).iterdir()] == ["error.log"]
    log = (store.folder(2) / "error.log").read_text(encoding="utf-8")
    assert "J0002 failed: It broke." in log
    assert "TRACEBACK" in log


def test_restart_keeps_waiting_jobs_and_fails_running_ones(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    _add(store)
    _add(store)
    store.mark_running(1)
    store.close()
    reopened = JobStore(tmp_path)
    assert [j.number for j in reopened.fail_interrupted()] == [1]
    states = {j.number: j.state for j in reopened.list_jobs()}
    assert states == {1: "failed", 2: "waiting"}
    assert (reopened.folder(2) / "input" / "doc.txt").exists()


def test_deletion_is_complete_and_audited(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    job = _add(store, replace(NEW, research_question="SECRET QUESTION"))
    store.delete(job, deleted_by="Root <root@x.test>")
    assert store.get(1) is None
    assert not store.folder(1).exists()
    assert b"SECRET QUESTION" not in (tmp_path / "jobs.db").read_bytes()
    lines = (tmp_path / "audit.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry.pop("deleted_at")
    assert entry == {
        "deleted_by": "Root <root@x.test>",
        "job": "J0001",
        "analysis": "quick",
        "knowledge_base": "Interviews",
    }
    assert _add(store).number == 2  # numbers are never reused


def test_an_old_report_can_be_added_with_an_owner(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    old = tmp_path / "old.html"
    old.write_text("<h1>Old</h1>", encoding="utf-8")
    job = store.add_finished_report(NEW, old, datetime(2026, 12, 10, 7, 24, tzinfo=UTC))
    assert (job.state, job.stem) == ("done", "20261210-0724Z_J0001_quick")
    assert job.submitted_at == "2026-12-10T07:24:00+00:00"
    copied = store.folder(1) / "output" / "20261210-0724Z_J0001_quick_report.html"
    assert copied.read_text(encoding="utf-8") == "<h1>Old</h1>"
    assert store.disk_bytes(1) == len("<h1>Old</h1>")


def test_a_job_keeps_its_list_of_terms(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    assert _add(store).terms == ()
    with store.staging() as staged:
        job = store.create(replace(NEW, terms=("政策", "cost, time")), staged)
    assert job.terms == ("政策", "cost, time")


def test_a_report_remembers_its_note_also_in_an_older_database(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    assert _add(store).note_id == ""
    store.set_note(1, "n1")
    store.close()
    with sqlite3.connect(tmp_path / "jobs.db") as db:
        db.execute("ALTER TABLE jobs DROP COLUMN note_id")
        db.execute("ALTER TABLE jobs DROP COLUMN terms")
    db.close()
    for expected in ("", "n2"):  # the second opening must keep the notes of the first
        reopened = JobStore(tmp_path)
        job = reopened.get(1)
        assert job is not None
        assert (job.note_id, job.terms) == (expected, ())
        reopened.set_note(1, "n2")
        reopened.close()
