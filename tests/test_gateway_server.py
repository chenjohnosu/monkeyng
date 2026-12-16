"""Tests for gateway.server against a fake Ollama: passthrough, streaming, queueing and the lease API."""

import asyncio
import socket
from collections.abc import AsyncIterator

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.scheduler import GatewaySettings
from gateway.server import JOB_HEADER, create_app

CHUNKS = [b'{"message":{"content":"a"}}\n', b'{"message":{"content":"b"}}\n', b'{"done":true}\n']


def _fake_ollama(seen: list[dict[str, str]]) -> web.Application:
    """A fake Ollama: lists one model and streams fixed chunks for chat."""
    app = web.Application()

    async def chat(request: web.Request) -> web.StreamResponse:
        seen.append({"path": request.path, "body": await request.text(), **request.headers})
        response = web.StreamResponse(status=200, headers={"Content-Type": "application/x-ndjson"})
        await response.prepare(request)
        for index, chunk in enumerate(CHUNKS):
            if index:
                await asyncio.sleep(0.01)
            await response.write(chunk)
        await response.write_eof()
        return response

    async def tags(request: web.Request) -> web.Response:
        seen.append({"path": request.path, "query": request.query_string})
        return web.json_response({"models": [{"name": "mistral:latest", "digest": "d"}]})

    app.router.add_post("/api/chat", chat)
    app.router.add_get("/api/tags", tags)
    return app


@pytest.fixture
async def gateway() -> AsyncIterator[tuple[TestClient[web.Request, web.Application], list[dict[str, str]]]]:
    """The real gateway app in front of the fake Ollama."""
    seen: list[dict[str, str]] = []
    upstream = TestServer(_fake_ollama(seen))
    async with upstream:
        settings = GatewaySettings(
            upstream_url=str(upstream.make_url("")).rstrip("/"),
            idle_before_job_s=0.0,
            poll_s=0.01,
        )
        client = TestClient(TestServer(create_app(settings)))
        async with client:
            yield client, seen


async def test_requests_pass_through_and_chat_streams_unchanged(
    gateway: tuple[TestClient[web.Request, web.Application], list[dict[str, str]]],
) -> None:
    client, seen = gateway

    tags = await client.get("/api/tags?x=1")
    assert tags.status == 200
    assert (await tags.json())["models"][0]["digest"] == "d"

    chat = await client.post("/api/chat", data=b'{"model":"m"}', headers={"X-Trace": "t1"})
    assert chat.status == 200
    assert chat.content_type == "application/x-ndjson"
    assert await chat.read() == b"".join(CHUNKS)

    assert seen[0] == {"path": "/api/tags", "query": "x=1"}
    assert seen[1]["body"] == '{"model":"m"}'
    assert seen[1]["X-Trace"] == "t1"


async def test_lease_api_and_job_traffic(
    gateway: tuple[TestClient[web.Request, web.Application], list[dict[str, str]]],
) -> None:
    client, seen = gateway

    assert (await client.post("/gateway/lease", json={})).status == 400

    first = await client.post("/gateway/lease", json={"job_id": "J1"})
    assert first.status == 200
    assert (await first.json())["granted"] is True

    second = await client.post("/gateway/lease", json={"job_id": "J2"})
    assert second.status == 409
    assert await second.json() == {"granted": False, "reason": "another job holds the lease"}

    blocked = await client.post("/api/chat", data=b"{}", headers={JOB_HEADER: "J2"})
    assert blocked.status == 409

    ok = await client.post("/api/chat", data=b"{}", headers={JOB_HEADER: "J1"})
    assert ok.status == 200
    assert await ok.read() == b"".join(CHUNKS)

    assert all(JOB_HEADER not in entry for entry in seen)

    assert (await client.post("/gateway/lease/J1/renew")).status == 200
    assert (await client.post("/gateway/lease/J2/renew")).status == 404

    state = await client.get("/gateway/status")
    assert (await state.json())["job"]["job_id"] == "J1"

    assert (await client.delete("/gateway/lease/J2")).status == 404
    assert (await client.delete("/gateway/lease/J1")).status == 204

    state = await client.get("/gateway/status")
    assert (await state.json())["job"] is None


async def test_chat_is_held_while_a_job_holds_the_lease(
    gateway: tuple[TestClient[web.Request, web.Application], list[dict[str, str]]],
) -> None:
    client, seen = gateway

    assert (await client.post("/gateway/lease", json={"job_id": "J1"})).status == 200

    task = asyncio.create_task(client.post("/api/chat", data=b"{}"))
    await asyncio.sleep(0.1)
    assert not task.done()
    assert seen == []
    state = await client.get("/gateway/status")
    assert (await state.json())["chat_waiting"] == 1

    assert (await client.delete("/gateway/lease/J1")).status == 204
    response = await asyncio.wait_for(task, 2)
    assert response.status == 200
    assert await response.read() == b"".join(CHUNKS)


async def test_unreachable_ollama_is_a_502() -> None:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    # a port that was just free, so nothing listens on it
    port = sock.getsockname()[1]
    sock.close()

    settings = GatewaySettings(
        upstream_url=f"http://127.0.0.1:{port}",
        idle_before_job_s=0.0,
        poll_s=0.01,
    )
    client = TestClient(TestServer(create_app(settings)))
    async with client:
        response = await client.post("/api/chat", data=b"{}")
        assert response.status == 502
        assert "unreachable" in (await response.json())["error"]

        state = await client.get("/gateway/status")
        status = await state.json()
        assert status["chat_waiting"] == 0
        assert status["chat_active"] == 0


async def test_chat_can_wait_for_the_job_without_sending_a_request(
    gateway: tuple[TestClient[web.Request, web.Application], list[dict[str, str]]],
) -> None:
    client, seen = gateway
    assert (await client.post("/gateway/lease", json={"job_id": "J1"})).status == 200
    waiting = asyncio.create_task(client.post("/gateway/chat/wait"))
    await asyncio.sleep(0.05)
    assert not waiting.done()
    assert (await client.delete("/gateway/lease/J1")).status == 204
    assert (await asyncio.wait_for(waiting, 2)).status == 204
    assert seen == [], "Ollama is not asked"
