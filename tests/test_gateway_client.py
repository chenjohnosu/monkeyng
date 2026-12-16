"""Tests for gateway.client and job traffic from OllamaClient, against a real gateway and fake Ollama."""

import asyncio
from collections.abc import AsyncIterator

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.client import GatewayClient
from gateway.scheduler import GatewaySettings
from gateway.server import JOB_HEADER, create_app
from monkey_core.llm_client import OllamaClient


def _fake_ollama() -> web.Application:
    """A fake Ollama: answers a chat with a fixed reply."""
    app = web.Application()

    async def chat(request: web.Request) -> web.Response:
        return web.json_response({"message": {"content": "hi"}, "done_reason": "stop"})

    app.router.add_post("/api/chat", chat)
    return app


@pytest.fixture
async def gateway_url() -> AsyncIterator[str]:
    """The real gateway app in front of the fake Ollama, by URL."""
    upstream = TestServer(_fake_ollama())
    async with upstream:
        settings = GatewaySettings(
            upstream_url=str(upstream.make_url("")).rstrip("/"),
            idle_before_job_s=0.0,
            poll_s=0.01,
        )
        client = TestClient(TestServer(create_app(settings)))
        async with client:
            yield str(client.make_url("")).rstrip("/")


async def test_client_takes_renews_and_releases_the_lease(gateway_url: str) -> None:
    async with GatewayClient(gateway_url, poll_s=0.01) as gw:
        assert await gw.try_lease("J1") == (True, "granted")
        assert await gw.try_lease("J2") == (False, "another job holds the lease")
        assert await gw.renew("J1") is True
        assert await gw.renew("J2") is False

        status = await gw.status()
        assert status["job"]["job_id"] == "J1"

        assert await gw.release("J2") is False
        assert await gw.release("J1") is True

        status = await gw.status()
        assert status["job"] is None


async def test_wait_for_lease_polls_until_granted(gateway_url: str) -> None:
    async with GatewayClient(gateway_url, poll_s=0.01) as gw:
        assert await gw.try_lease("J1") == (True, "granted")
        reasons: list[str] = []
        waiter = asyncio.create_task(gw.wait_for_lease("J2", on_wait=reasons.append))

        await asyncio.sleep(0.05)
        assert not waiter.done()

        assert await gw.release("J1") is True
        await asyncio.wait_for(waiter, 2)

        assert reasons
        assert all(reason == "another job holds the lease" for reason in reasons)

        status = await gw.status()
        assert status["job"]["job_id"] == "J2"


async def test_ollama_client_sends_the_job_header(gateway_url: str) -> None:
    async with OllamaClient(base_url=gateway_url, headers={JOB_HEADER: "J1"}, max_retries=0) as llm:
        with pytest.raises(aiohttp.ClientResponseError) as raised:
            await llm.generate_text("p")
        assert raised.value.status == 409

        async with GatewayClient(gateway_url) as gw:
            assert await gw.try_lease("J1") == (True, "granted")
            assert await llm.generate_text("p") == "hi"

        assert llm.headers == {JOB_HEADER: "J1"}
