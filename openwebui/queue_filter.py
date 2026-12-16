"""
title: Monkey Queue
author: Johnny Chen
version: 1.0.0
license: PolyForm-Noncommercial-1.0.0
description: Shows "Analysis Running" while a report uses the GPU; the message sends itself afterwards.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

import aiohttp
from pydantic import BaseModel, Field

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]


class Filter:
    """Open WebUI filter that holds a chat message while a job has the GPU."""

    class Valves(BaseModel):
        """Where the model gateway is."""

        GATEWAY_URL: str = Field(default="http://monkey-gateway:11434")

    def __init__(self) -> None:
        self.valves = self.Valves()

    async def inlet(
        self, body: dict[str, Any], __event_emitter__: EventEmitter | None = None
    ) -> dict[str, Any]:
        """Wait for the running job, showing a spinner; never change or block the message itself."""

        async def show(text: str, done: bool) -> None:
            if __event_emitter__ is not None:
                await __event_emitter__({"type": "status", "data": {"description": text, "done": done}})

        base = self.valves.GATEWAY_URL.rstrip("/")
        with suppress(aiohttp.ClientError, TimeoutError):
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=5)) as session:
                async with session.get(f"{base}/gateway/status") as response:
                    status: dict[str, Any] = await response.json()
                if not (status["shared_gpu"] and status["job"]):
                    return body
                await show("Analysis Running", False)
                outcome = "Stopped waiting"
                try:
                    async with session.post(f"{base}/gateway/chat/wait") as wait:
                        await wait.read()
                    outcome = "Analysis finished"
                finally:
                    await show(outcome, True)
        return body
