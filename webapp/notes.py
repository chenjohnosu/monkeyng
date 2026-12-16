"""Keeps each finished report in its owner's Open WebUI Notes, where they manage and delete it."""

from __future__ import annotations

import asyncio
from collections import defaultdict

from webapp.jobs import Job, JobStore
from webapp.openwebui_api import Account, OpenWebUIClient
from webapp.pipeline import PRESETS

__all__ = ["NoteSync"]

_NO_TEXT = "This report was made before reports were added to Notes. Open the full report to read it."


class NoteSync:
    """Matches a user's finished reports with their notes, using the user's own login."""

    def __init__(self, store: JobStore, webui: OpenWebUIClient) -> None:
        self._store = store
        self._webui = webui
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def sync(self, account: Account, site: str) -> None:
        """Add a note for each new report; delete the reports whose note the user deleted."""
        async with self._locks[account.user_id]:  # two open tabs must not add a report twice
            for job in self._store.list_jobs(account.user_id):
                if job.state != "done":
                    continue
                if not job.note_id:
                    title = f"{job.kb_name}: {PRESETS[job.preset].title} ({job.label})"
                    note_id = await self._webui.create_note(title, self._text(job, site), account.token)
                    self._store.set_note(job.number, note_id)
                elif not await self._webui.note_exists(job.note_id, account.token):
                    self._store.delete(
                        job, deleted_by=f"{account.name} <{account.email}> (deleted the note)"
                    )

    def _text(self, job: Job, site: str) -> str:
        """Return the note's Markdown: a link to the full report, then the report's text."""
        note = self._store.folder(job.number) / "output" / f"{job.stem}_note.md"
        try:
            text = note.read_text(encoding="utf-8")
        except FileNotFoundError:
            text = _NO_TEXT
        # openwebui/loader.js points links that end in #reports at the host the user came in on.
        link = f"[Open the full report]({site}/jobs/{job.number}/report#reports)"
        return f"{link}\n\nDeleting this note also deletes the full report for good.\n\n{text}"
