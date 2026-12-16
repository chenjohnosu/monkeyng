"""Tests for the shared Open WebUI login: re-checks, role changes and removed accounts."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from aiohttp.test_utils import TestServer

from tests.fakes.fake_openwebui import FakeOpenWebUI
from webapp.openwebui_api import OpenWebUIClient, SignInError
from webapp.sessions import SignedInAccounts


@pytest.fixture
def webui() -> FakeOpenWebUI:
    return FakeOpenWebUI()


@pytest.fixture
async def client(webui: FakeOpenWebUI) -> AsyncIterator[OpenWebUIClient]:
    async with TestServer(webui.app) as server:
        client = OpenWebUIClient(str(server.make_url("/")))
        yield client
        await client.aclose()


async def test_accounts_are_remembered_for_a_few_minutes(
    webui: FakeOpenWebUI, client: OpenWebUIClient
) -> None:
    now = [0.0]
    accounts = SignedInAccounts(client, recheck_s=300, clock=lambda: now[0])
    assert (await accounts.account("tok-ann")).name == "Ann"
    webui.users["ann@x.test"]["role"] = "admin"
    now[0] = 299
    assert not (await accounts.account("tok-ann")).is_admin
    assert webui.tokens_seen == ["tok-ann"]
    assert (await accounts.account("tok-bob")).name == "Bob"  # another login is another person
    now[0] = 300
    assert (await accounts.account("tok-ann")).is_admin
    del webui.users["ann@x.test"]
    now[0] = 600
    with pytest.raises(SignInError):
        await accounts.account("tok-ann")


async def test_no_login_is_refused_without_asking_open_webui(
    webui: FakeOpenWebUI, client: OpenWebUIClient
) -> None:
    with pytest.raises(SignInError, match="Sign in to Open WebUI"):
        await SignedInAccounts(client).account("")
    assert webui.tokens_seen == []
