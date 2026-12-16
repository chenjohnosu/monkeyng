"""Tests of the chat tool against the real report server and a fake Open WebUI."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, get_args

import pytest

from openwebui.monkey_tool import Analysis, Tools, _login_token
from tests.test_report_server import Site, _finish, site  # noqa: F401
from webapp.pipeline import PRESETS

KB1 = {"type": "collection", "id": "kb1", "name": "Interviews"}
KB2 = {"type": "collection", "id": "kb2", "name": "Survey"}


def _request(name: str = "ann") -> SimpleNamespace:
    """Return a stand-in Open WebUI request of a signed-in user."""
    headers = {"Authorization": f"Bearer tok-{name}", "host": "team-pc.test:3000",
               "x-forwarded-proto": "https"}
    return SimpleNamespace(headers=headers, cookies={})


@pytest.fixture
def tools(site: Site) -> Tools:  # noqa: F811
    tools = Tools()
    tools.valves.REPORTS_URL = str(site.server.make_url("/"))
    return tools


def test_every_job_type_can_be_started_from_chat() -> None:
    assert set(get_args(Analysis)) == set(PRESETS)
    public = [name for name in vars(Tools) if not name.startswith("_") and name != "Valves"]
    assert public == ["start_analysis"]


async def test_an_attached_knowledge_base_becomes_a_job(site: Site, tools: Tools) -> None:  # noqa: F811
    events: list[dict[str, Any]] = []

    async def emitter(event: dict[str, Any]) -> None:
        events.append(event)

    async with site.scheduler.chat_slot():
        reply = await tools.start_analysis(
            "quick", __files__=[KB1], __request__=_request(), __event_emitter__=emitter
        )
    assert "J0001" in reply
    assert "position 1" in reply
    assert "(https://team-pc.test:3100/#reports)" in reply
    assert events[-1]["type"] == "status"
    assert events[-1]["data"]["done"] is True
    assert "J0001" in events[-1]["data"]["description"]
    ann = await site.browser("ann")
    job = await _finish(ann, 1)
    assert (job["title"], job["knowledge_base"], job["mine"]) == ("Quick look", "Interviews", True)
    assert "RATIONALE" not in reply, "results are never returned to the chat"


async def test_a_knowledge_base_can_be_named(site: Site, tools: Tools) -> None:  # noqa: F811
    reply = await tools.start_analysis(
        "themes", knowledge_base="survey", __files__=[KB1], __request__=_request("root")
    )
    assert "Survey" in reply
    refused = await tools.start_analysis("themes", knowledge_base="Survey", __request__=_request("ann"))
    assert refused.startswith("Error:")
    assert "can use: Interviews" in refused


async def test_chat_files_and_comparisons(site: Site, tools: Tools) -> None:  # noqa: F811
    chat_file = {"type": "file", "id": "f1", "file": {"id": "f1"}}
    reply = await tools.start_analysis("themes", __files__=[chat_file], __request__=_request())
    assert "chat files" in reply
    job = await _finish(await site.browser("ann"), 1)
    assert job["knowledge_base"] == "chat files", "the report and its note need a name"
    for names, files in (
        ({}, [KB1, KB2]),
        ({"compare_with": "Survey"}, [KB1]),
        ({"knowledge_base": "Interviews", "compare_with": "Survey"}, []),
    ):
        refused = await tools.start_analysis(
            "comparison", **names, __files__=files, __request__=_request("root")
        )
        assert "at most 1" in refused  # both knowledge bases were chosen; the test server allows 1


async def test_refusals_are_explained_and_start_nothing(site: Site, tools: Tools) -> None:  # noqa: F811
    nothing = await tools.start_analysis("quick", __request__=_request())
    assert "can use: Interviews" in nothing
    question = await tools.start_analysis("interview", __files__=[KB1], __request__=_request())
    assert "Enter a research question" in question
    login = await tools.start_analysis("quick", __files__=[KB1])
    assert "sign in again" in login
    expired = await tools.start_analysis("quick", __files__=[KB1], __request__=_request("nobody"))
    assert "Sign in to Open WebUI" in expired or "login has expired" in expired
    assert not list(site.root.glob("J*"))
    tools.valves.REPORTS_URL = "http://127.0.0.1:1"
    offline = await tools.start_analysis("quick", __files__=[KB1], __request__=_request())
    assert "cannot be reached" in offline
    for reply in (nothing, question, login, expired, offline):
        assert reply.startswith("Error:")


def test_login_token_reads_header_then_cookie() -> None:
    def req(headers: dict[str, str], cookies: dict[str, str]) -> SimpleNamespace:
        return SimpleNamespace(headers=headers, cookies=cookies)

    assert _login_token(None) == ""
    assert _login_token(req({"Authorization": "Bearer abc"}, {"token": "cook"})) == "abc"
    assert _login_token(req({}, {"token": "cook"})) == "cook"
    assert _login_token(req({}, {})) == ""
