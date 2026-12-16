"""Give reports made before the job service an owner, so that they appear on the report page."""

from __future__ import annotations

import argparse
import html
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from webapp.jobs import Job, JobStore, NewJob
from webapp.pipeline import PRESETS

_TITLE_RE = re.compile("<h1>(.*?)</h1>")
_META_RE = re.compile(r'<p class="meta">.*?(\d+) documents &middot; (\d{4}-\d\d-\d\d \d\d:\d\d)')


def import_reports(store: JobStore, folder: Path, owner_id: str, owner_name: str) -> list[Job]:
    """Copy every report in folder into the store, oldest first; skip ones already imported."""
    presets = {preset.title: key for key, preset in PRESETS.items()}
    imported = {path.read_bytes() for path in store.root.glob("J*/output/*_report.html")}
    pending: list[tuple[datetime, str, str, int, Path]] = []
    for path in folder.glob("*.html"):
        text = path.read_text(encoding="utf-8")
        title_match = _TITLE_RE.search(text)
        meta_match = _META_RE.search(text)
        if title_match is None or meta_match is None:
            continue
        title = html.unescape(title_match.group(1))
        kb_name, sep, preset_title = title.rpartition(": ")
        preset = presets.get(preset_title)
        if sep == "" or preset is None:
            continue
        if path.read_bytes() in imported:
            continue
        # The old page wrote local time without a zone.
        created = datetime.strptime(meta_match.group(2), "%Y-%m-%d %H:%M").astimezone()
        pending.append((created, kb_name, preset, int(meta_match.group(1)), path))
    pending.sort(key=lambda item: item[0])
    jobs = []
    for created, kb_name, preset, documents, path in pending:
        new = NewJob(
            owner_id,
            owner_name,
            preset,
            kb_name,
            research_question="",
            topic="",
            uses_gpu=PRESETS[preset].uses_gpu,
            documents=documents,
            characters=0,
        )
        jobs.append(store.add_finished_report(new, path, created))
    return jobs


def main(argv: Sequence[str] | None = None) -> int:
    """Import the reports and list them."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--jobs-dir", type=Path, required=True)
    parser.add_argument("--owner-id", required=True)
    parser.add_argument("--owner-name", required=True)
    args = parser.parse_args(argv)
    store = JobStore(args.jobs_dir)
    try:
        jobs = import_reports(store, args.reports_dir, args.owner_id, args.owner_name)
    finally:
        store.close()
    for job in jobs:
        print(f"{job.label}: {job.kb_name}, {PRESETS[job.preset].title}, {job.submitted_at}")
    print(f"{len(jobs)} reports imported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
