"""Tests for account lookup and document copying against a fake Open WebUI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer

from tests.fakes.fake_openwebui import FakeOpenWebUI
from webapp.jobs import LimitError, Limits
from webapp.openwebui_api import (
    KnowledgeBase,
    OpenWebUIClient,
    OpenWebUIError,
    SignInError,
    load_documents,
)

KB1 = KnowledgeBase("kb1", "Interviews")
FILES = [("Interviews", "f1")]


@pytest.fixture
def webui() -> FakeOpenWebUI:
    return FakeOpenWebUI()


@pytest.fixture
async def client(webui: FakeOpenWebUI) -> AsyncIterator[OpenWebUIClient]:
    async with TestServer(webui.app) as server:
        client = OpenWebUIClient(str(server.make_url("/")))
        yield client
        await client.aclose()


async def test_the_account_behind_a_login(webui: FakeOpenWebUI, client: OpenWebUIClient) -> None:
    ann = await client.check("tok-ann")
    assert (ann.user_id, ann.name, ann.email, ann.is_admin) == ("id-ann", "Ann", "ann@x.test", False)
    assert ann.token == "tok-ann"
    assert (await client.check("tok-root")).is_admin
    with pytest.raises(SignInError, match="Sign in to Open WebUI"):
        await client.check("tok-nobody")
    webui.users["bob@x.test"]["role"] = "pending"
    with pytest.raises(SignInError, match="not active yet"):
        await client.check("tok-bob")


async def test_each_call_uses_only_its_own_login(client: OpenWebUIClient) -> None:
    """A login cookie from one user's answer must not be sent for another user."""
    await client.check("tok-root")
    assert await client.knowledge_bases("tok-ann") == [KB1]
    session = client._session
    assert session is not None
    assert not list(session.cookie_jar)
    assert not hasattr(client, "sign_in"), "the report page never handles passwords"


async def test_documents_and_originals_are_copied(
    webui: FakeOpenWebUI, client: OpenWebUIClient, tmp_path: Path
) -> None:
    webui.files["kb1"].append({"id": "f3", "filename": "c.md", "text": "Line one.\r\n\r\nLine two."})
    assert await client.file_ids(KB1, "tok-ann") == ["f1", "f3"]
    files = [("Interviews", "f1"), ("Other", "f3")]
    assert await client.copy_documents(files, "tok-ann", tmp_path, Limits()) == (2, 55)
    docs, originals, groups = load_documents(tmp_path)
    assert [(d.file_name, d.markdown) for d in docs] == [
        ("a.docx", "Battery warranty complaints rose."),
        ("c.md", "Line one.\r\n\r\nLine two."),
    ]
    assert groups == ("Interviews", "Other")
    assert originals[docs[0].doc_id].data == b"ORIGINAL"
    assert originals[docs[0].doc_id].file_name == "a.docx"


async def test_a_missing_original_is_allowed(
    webui: FakeOpenWebUI, client: OpenWebUIClient, tmp_path: Path
) -> None:
    webui.original = None
    await client.copy_documents(FILES, "tok-ann", tmp_path, Limits())
    docs, originals, _ = load_documents(tmp_path)
    assert len(docs) == 1
    assert originals == {}


async def test_copying_respects_access_and_limits(
    webui: FakeOpenWebUI, client: OpenWebUIClient, tmp_path: Path
) -> None:
    with pytest.raises(OpenWebUIError, match="HTTP 404"):
        await client.file_ids(KB1, "tok-bob")
    with pytest.raises(LimitError, match="1 documents"):
        await client.copy_documents(FILES, "tok-ann", tmp_path, Limits(max_documents=0))
    with pytest.raises(LimitError, match="more than 10 characters"):
        await client.copy_documents(FILES, "tok-ann", tmp_path, Limits(max_characters=10))
    webui.files["kb1"][0]["text"] = ""
    with pytest.raises(OpenWebUIError, match="no extracted text"):
        await client.copy_documents(FILES, "tok-ann", tmp_path, Limits())


async def test_an_empty_knowledge_base_is_refused(
    webui: FakeOpenWebUI, client: OpenWebUIClient
) -> None:
    webui.files["kb1"].clear()
    with pytest.raises(OpenWebUIError, match="'Interviews' has no documents"):
        await client.file_ids(KB1, "tok-ann")


async def test_notes_are_private_and_only_a_clear_answer_means_deleted(
    webui: FakeOpenWebUI, client: OpenWebUIClient
) -> None:
    note_id = await client.create_note("Title", "Some *text*", "tok-ann")
    assert webui.notes[note_id] == {
        "title": "Title",
        "data": {"content": {"md": "Some *text*"}},
        "access_grants": [],
        "owner": "ann",
    }
    assert await client.note_exists(note_id, "tok-ann") is True
    assert await client.note_exists("gone/../x", "tok-ann") is False
    with pytest.raises(OpenWebUIError, match="HTTP 403"):
        await client.note_exists(note_id, "tok-bob")
    for status in (401, 500):  # Open WebUI answers 401 when Notes are turned off for the user
        webui.notes_status = status
        with pytest.raises(OpenWebUIError, match=f"HTTP {status}") as caught:
            await client.note_exists(note_id, "tok-ann")
        assert not isinstance(caught.value, SignInError)
        with pytest.raises(OpenWebUIError, match=f"HTTP {status}"):
            await client.create_note("Title", "Text", "tok-ann")
