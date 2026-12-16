"""Tests of the "Analysis Running" filter against the real gateway."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from aiohttp.test_utils import TestServer

from gateway.scheduler import GatewaySettings, Scheduler
from gateway.server import create_app
from openwebui.queue_filter import Filter

BODY = {"messages": [{"role": "user", "content": "Hi"}]}


class Chat:
    """A chat that sends its messages through the filter."""

    def __init__(self, scheduler: Scheduler, url: str) -> None:
        self.scheduler = scheduler
        self.filter = Filter()
        self.filter.valves.GATEWAY_URL = url
        self.shown: list[tuple[str, bool]] = []

    async def emit(self, event: dict[str, Any]) -> None:
        assert event["type"] == "status"
        self.shown.append((event["data"]["description"], event["data"]["done"]))

    async def send(self) -> dict[str, Any]:
        return await self.filter.inlet(BODY, __event_emitter__=self.emit)


async def _until(condition: Any) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.fixture
async def chat() -> AsyncIterator[Chat]:
    scheduler = Scheduler(GatewaySettings(idle_before_job_s=0.2, poll_s=0.01))
    async with TestServer(create_app(scheduler=scheduler), handler_cancellation=True) as server:
        yield Chat(scheduler, str(server.make_url("/")))


async def test_messages_pass_at_once_when_no_job_runs(chat: Chat) -> None:
    assert await chat.send() is BODY
    assert chat.shown == []
    assert chat.scheduler.last_chat is None


async def test_a_message_waits_for_the_job_and_goes_before_the_next_one(chat: Chat) -> None:
    assert chat.scheduler.try_lease("J1")[0]
    sent = asyncio.create_task(chat.send())
    await _until(lambda: chat.scheduler.chat_waiting == 1)
    assert chat.shown == [("Analysis Running", False)]
    assert not sent.done()
    await chat.scheduler.release("J1")
    assert chat.scheduler.try_lease("J2") == (False, "chat is in progress")
    assert await sent is BODY
    assert chat.shown[-1] == ("Analysis finished", True)
    assert chat.scheduler.try_lease("J2")[0] is False  # the message still has to reach the model


async def test_a_stopped_message_stops_waiting(chat: Chat) -> None:
    assert chat.scheduler.try_lease("J1")[0]
    sent = asyncio.create_task(chat.send())
    await _until(lambda: chat.scheduler.chat_waiting == 1)
    sent.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sent
    await _until(lambda: chat.scheduler.chat_waiting == 0)
    assert chat.shown[-1] == ("Stopped waiting", True)


async def test_jobs_elsewhere_do_not_hold_chat(chat: Chat) -> None:
    chat.scheduler.settings = GatewaySettings(shared_gpu=False)
    assert chat.scheduler.try_lease("J1")[0]
    assert await chat.send() is BODY
    assert chat.shown == []


async def test_a_missing_gateway_does_not_block_chat(chat: Chat) -> None:
    chat.filter.valves.GATEWAY_URL = "http://127.0.0.1:1"
    assert await chat.send() is BODY
    assert await Filter().inlet(BODY) is BODY
