"""Tests for keeping finished reports in their owner's Open WebUI Notes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer

from tests.fakes.fake_openwebui import FakeOpenWebUI
from webapp.jobs import JobStore, NewJob
from webapp.notes import NoteSync
from webapp.openwebui_api import Account, OpenWebUIClient, OpenWebUIError

SITE = "http://team-host.test:3100"
ANN = Account("id-ann", "Ann", "ann@x.test", False, "tok-ann")
ROOT = Account("id-root", "Root", "root@x.test", True, "tok-root")
NEW = NewJob("id-ann", "Ann", "quick", "Interviews", "", "", True, 1, 10)


@dataclass
class Setup:
    """A job store, a fake Open WebUI and the code under test."""

    store: JobStore
    webui: FakeOpenWebUI
    notes: NoteSync

    def add(self, owner_id: str = "id-ann", text: str | None = "**Quick look**\n") -> int:
        """Add a waiting job, or a finished report if it has text."""
        with self.store.staging() as staged:
            number = self.store.create(replace(NEW, owner_id=owner_id), staged).number
        if text is not None:
            output = self.store.folder(number) / "output"
            output.mkdir()
            (output / "S_note.md").write_text(text, encoding="utf-8")
            self.store.mark_done(number, stem="S", failed_steps=())
        return number

    def note_of(self, number: int) -> str:
        """Return the id of the note a report was put in."""
        job = self.store.get(number)
        assert job is not None
        return job.note_id


@pytest.fixture
async def setup(tmp_path: Path) -> AsyncIterator[Setup]:
    webui = FakeOpenWebUI()
    async with TestServer(webui.app) as server:
        client = OpenWebUIClient(str(server.make_url("/")))
        store = JobStore(tmp_path)
        yield Setup(store, webui, NoteSync(store, client))
        await client.aclose()


async def test_each_finished_report_gets_one_note(setup: Setup) -> None:
    number = setup.add()
    waiting = setup.add(text=None)
    await asyncio.gather(setup.notes.sync(ANN, SITE), setup.notes.sync(ANN, SITE))
    assert list(setup.webui.notes) == [setup.note_of(number)]
    note = setup.webui.notes[setup.note_of(number)]
    assert note["owner"] == "ann"
    assert note["title"] == "Interviews: Quick look (J0001)"
    text = note["data"]["content"]["md"]
    assert text.startswith(f"[Open the full report]({SITE}/jobs/1/report#reports)\n\n")
    assert "Deleting this note also deletes the full report for good." in text
    assert text.endswith("\n\n**Quick look**\n")
    assert setup.note_of(waiting) == ""


async def test_a_report_without_text_still_gets_a_note(setup: Setup) -> None:
    number = setup.add()
    (setup.store.folder(number) / "output" / "S_note.md").unlink()
    await setup.notes.sync(ANN, SITE)
    text = setup.webui.notes[setup.note_of(number)]["data"]["content"]["md"]
    assert f"({SITE}/jobs/1/report#reports)" in text
    assert "before reports were added to Notes" in text


async def test_deleting_the_note_deletes_only_that_report(setup: Setup) -> None:
    first, second = setup.add(), setup.add()
    await setup.notes.sync(ANN, SITE)
    del setup.webui.notes[setup.note_of(first)]
    await setup.notes.sync(ANN, SITE)
    assert setup.store.get(first) is None
    assert not setup.store.folder(first).exists()
    assert setup.store.get(second) is not None
    assert len(setup.webui.notes) == 1, "a deleted report must not come back"
    entry = json.loads((setup.store.root / "audit.log").read_text(encoding="utf-8"))
    assert entry["deleted_by"] == "Ann <ann@x.test> (deleted the note)"


@pytest.mark.parametrize("status", [401, 403, 500, 503])
async def test_an_unclear_answer_never_deletes(setup: Setup, status: int) -> None:
    number = setup.add()
    await setup.notes.sync(ANN, SITE)
    setup.webui.notes_status = status
    with pytest.raises(OpenWebUIError):
        await setup.notes.sync(ANN, SITE)
    assert setup.store.get(number) is not None


async def test_a_note_without_an_id_is_not_taken_for_a_deleted_one(setup: Setup) -> None:
    number = setup.add()
    setup.webui.lose_notes = True
    for _ in range(2):
        with pytest.raises(OpenWebUIError, match="did not create"):
            await setup.notes.sync(ANN, SITE)
    assert setup.store.get(number) is not None
    assert setup.note_of(number) == ""


async def test_only_the_users_own_reports_are_touched(setup: Setup) -> None:
    """An administrator sees every report, but must not get or delete other people's notes."""
    number = setup.add()
    await setup.notes.sync(ROOT, SITE)
    assert setup.webui.notes == {}
    await setup.notes.sync(ANN, SITE)
    setup.webui.notes.clear()
    await setup.notes.sync(ROOT, SITE)
    assert setup.store.get(number) is not None
