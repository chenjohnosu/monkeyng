"""Job records of the report service: a SQLite table plus one folder of files per job."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from monkey_core.provenance import utc_now
from monkey_core.provenance_bundle import artifact_names

__all__ = ["ACTIVE_STATES", "Job", "JobState", "JobStore", "LimitError", "Limits", "NewJob"]

JobState = Literal["waiting", "running", "done", "failed", "cancelled"]
ACTIVE_STATES: tuple[JobState, ...] = ("waiting", "running")
INTERRUPTED = "The server restarted while this job was running. Submit it again."

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    number INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id TEXT NOT NULL,
    owner_name TEXT NOT NULL,
    preset TEXT NOT NULL,
    kb_name TEXT NOT NULL,
    research_question TEXT NOT NULL,
    topic TEXT NOT NULL,
    uses_gpu INTEGER NOT NULL,
    documents INTEGER NOT NULL,
    characters INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'waiting',
    message TEXT NOT NULL DEFAULT '',
    stem TEXT NOT NULL DEFAULT '',
    failed_steps TEXT NOT NULL DEFAULT '[]',
    submitted_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    note_id TEXT NOT NULL DEFAULT '',
    terms TEXT NOT NULL DEFAULT '[]'
)
"""

# Columns added after the first version: an older database gets them when it is opened.
_ADDED_COLUMNS = {"note_id": "TEXT NOT NULL DEFAULT ''", "terms": "TEXT NOT NULL DEFAULT '[]'"}


@dataclass(frozen=True)
class Limits:
    """Configurable limits on reports."""

    max_documents: int = 50
    max_characters: int = 1500000
    max_waiting: int = 10
    max_active_per_user: int = 2
    max_run_s: float = 7200.0


class LimitError(Exception):
    """A submission that exceeds a limit; the message is shown to the user."""


@dataclass(frozen=True)
class NewJob:
    """A job as submitted."""

    owner_id: str
    owner_name: str
    preset: str
    kb_name: str
    research_question: str
    topic: str
    uses_gpu: bool
    documents: int
    characters: int
    terms: tuple[str, ...] = field(default=(), kw_only=True)


@dataclass(frozen=True)
class Job(NewJob):
    """A stored job."""

    number: int
    state: JobState
    message: str
    stem: str
    failed_steps: tuple[str, ...]
    submitted_at: str
    started_at: str | None
    finished_at: str | None
    note_id: str = ""

    @property
    def label(self) -> str:
        """Job number as shown to users, such as J0042."""
        return f"J{self.number:04d}"


def _job(row: sqlite3.Row) -> Job:
    values = dict(row)
    values["uses_gpu"] = bool(values["uses_gpu"])
    values["failed_steps"] = tuple(json.loads(values["failed_steps"]))
    values["terms"] = tuple(json.loads(values["terms"]))
    return Job(**values)


class JobStore:
    """Keeps job rows in jobs.db, files in J<number>/ and deletions in audit.log, under one root."""

    def __init__(self, root: str | Path, limits: Limits | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._limits = limits if limits is not None else Limits()
        self._db = sqlite3.connect(self.root / "jobs.db")
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA secure_delete = ON")
        with self._db:
            self._db.executescript(_SCHEMA)
            columns = [row["name"] for row in self._db.execute("PRAGMA table_info(jobs)")]
            for name, kind in _ADDED_COLUMNS.items():  # columns added after the first version
                if name not in columns:
                    self._db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")

    @property
    def limits(self) -> Limits:
        """The limits applied to this store's submissions and runs."""
        return self._limits

    def close(self) -> None:
        """Close the database."""
        self._db.close()

    def folder(self, number: int) -> Path:
        """Return the job's folder; it holds input/, output/ and error.log."""
        return self.root / f"J{number:04d}"

    @contextmanager
    def staging(self) -> Iterator[Path]:
        """Yield an empty folder for a submission's documents; removed unless create() takes it over."""
        incoming = self.root / "incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(dir=incoming))
        try:
            yield path
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def check_limits(self, owner_id: str) -> None:
        """Raise LimitError if the queue is full or the user already has enough active jobs."""
        rows = self._db.execute(
            "SELECT state FROM jobs WHERE owner_id = ?", (owner_id,)
        ).fetchall()
        active = sum(1 for row in rows if row[0] in ACTIVE_STATES)
        if active >= self._limits.max_active_per_user:
            message = (
                f"You already have {active} jobs waiting or running. "
                "Wait for one to finish, or delete one."
            )
            raise LimitError(message)
        waiting = self._db.execute("SELECT COUNT(*) FROM jobs WHERE state = 'waiting'").fetchone()[0]
        if waiting >= self._limits.max_waiting:
            raise LimitError("The job queue is full. Try again later.")

    def create(self, new: NewJob, staged: Path) -> Job:
        """Store a waiting job and move its staged documents to its input folder."""
        self.check_limits(new.owner_id)
        with self._db:
            number = self._insert(new, utc_now())
            staged.rename(self.folder(number) / "input")
        return cast("Job", self.get(number))

    def add_finished_report(self, new: NewJob, report: Path, created: datetime) -> Job:
        """Add a report made before jobs were recorded; it has no provenance files."""
        at = created.astimezone(UTC).isoformat(timespec="seconds")
        with self._db:
            number = self._insert(new, at)
            names = artifact_names(created, number, new.preset)
            out_dir = self.folder(number) / "output"
            out_dir.mkdir()
            shutil.copyfile(report, out_dir / names.report)
            self._db.execute(
                "UPDATE jobs SET state = 'done', stem = ?, finished_at = ? WHERE number = ?",
                (names.stem, at, number),
            )
        return cast("Job", self.get(number))

    def _insert(self, new: NewJob, submitted_at: str) -> int:
        """Insert a waiting job and create its empty folder; the caller commits."""
        values = {**asdict(new), "submitted_at": submitted_at}
        values["terms"] = json.dumps(list(new.terms), ensure_ascii=False)
        columns = list(values)
        cursor = self._db.execute(
            f"INSERT INTO jobs ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
            tuple(values.values()),
        )
        number = cursor.lastrowid
        assert number is not None
        folder = self.folder(number)
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        return number

    def _select(self, clause: str = "", values: Sequence[Any] = ()) -> list[Job]:
        rows = self._db.execute(f"SELECT * FROM jobs {clause}", tuple(values)).fetchall()
        return [_job(row) for row in rows]

    def get(self, number: int) -> Job | None:
        """Return one job, or None."""
        jobs = self._select("WHERE number = ?", (number,))
        return jobs[0] if jobs else None

    def list_jobs(self, owner_id: str | None = None) -> list[Job]:
        """Return all jobs, or one owner's, newest first."""
        if owner_id is None:
            return self._select("ORDER BY number DESC")
        return self._select("WHERE owner_id = ? ORDER BY number DESC", (owner_id,))

    def queue(self) -> list[Job]:
        """Return the running and waiting jobs in the order they were submitted."""
        marks = ", ".join("?" for _ in ACTIVE_STATES)
        return self._select(f"WHERE state IN ({marks}) ORDER BY number", ACTIVE_STATES)

    def next_waiting(self, uses_gpu: bool) -> Job | None:
        """Return the oldest waiting job of the GPU or the non-GPU lane, or None."""
        jobs = self._select(
            "WHERE state = 'waiting' AND uses_gpu = ? ORDER BY number LIMIT 1",
            (int(uses_gpu),),
        )
        return jobs[0] if jobs else None

    def mark_running(self, number: int) -> None:
        """Record that the job has started."""
        with self._db:
            self._db.execute(
                "UPDATE jobs SET state = 'running', started_at = ? WHERE number = ?",
                (utc_now(), number),
            )

    def mark_done(self, number: int, *, stem: str, failed_steps: Sequence[str]) -> None:
        """Record a finished report and its failed steps; the zip now holds the copied documents."""
        with self._db:
            input_dir = self.folder(number) / "input"
            if input_dir.exists():
                shutil.rmtree(input_dir)
            self._db.execute(
                "UPDATE jobs SET state = 'done', message = '', stem = ?, failed_steps = ?, "
                "finished_at = ? WHERE number = ?",
                (stem, json.dumps(list(failed_steps)), utc_now(), number),
            )

    def set_note(self, number: int, note_id: str) -> None:
        """Remember the Open WebUI note that holds this report."""
        with self._db:
            self._db.execute("UPDATE jobs SET note_id = ? WHERE number = ?", (note_id, number))

    def mark_ended(
        self, number: int, state: Literal["failed", "cancelled"], message: str, details: str = ""
    ) -> None:
        """Record a job that ended without a report: keep only its error log."""
        folder = self.folder(number)
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        first = f"{utc_now()} J{number:04d} {state}: {message}"
        text = first + (f"\n\n{details}" if details else "") + "\n"
        (folder / "error.log").write_text(text, encoding="utf-8")
        with self._db:
            self._db.execute(
                "UPDATE jobs SET state = ?, message = ?, finished_at = ? WHERE number = ?",
                (state, message, utc_now(), number),
            )

    def fail_interrupted(self) -> list[Job]:
        """Clean up after a previous process: fail its running jobs and return them."""
        shutil.rmtree(self.root / "incoming", ignore_errors=True)
        jobs = self._select("WHERE state = 'running' ORDER BY number")
        for job in jobs:
            self.mark_ended(job.number, "failed", INTERRUPTED)
        return jobs

    def delete(self, job: Job, *, deleted_by: str) -> None:
        """Delete a job and its files for good, leaving one line in audit.log."""
        entry = {
            "deleted_at": utc_now(),
            "deleted_by": deleted_by,
            "job": job.label,
            "analysis": job.preset,
            "knowledge_base": job.kb_name,
        }
        with (self.root / "audit.log").open("a", encoding="utf-8") as audit:
            audit.write(json.dumps(entry, ensure_ascii=False) + "\n")
        shutil.rmtree(self.folder(job.number), ignore_errors=True)
        with self._db:
            self._db.execute("DELETE FROM jobs WHERE number = ?", (job.number,))

    def disk_bytes(self, number: int) -> int:
        """Return the size of a job's files."""
        folder = self.folder(number)
        if not folder.is_dir():
            return 0
        return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
