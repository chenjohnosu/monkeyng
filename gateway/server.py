"""Ollama gateway HTTP server. Run with ``python -m gateway.server``."""

import os
from collections.abc import AsyncIterator

import aiohttp
from aiohttp import web

from gateway.scheduler import GatewaySettings, LeaseError, Scheduler

__all__ = ["JOB_HEADER", "QUEUED_PATHS", "create_app", "main", "settings_from_env"]

JOB_HEADER = "X-Monkey-Job"
QUEUED_PATHS: frozenset[str] = frozenset({
    "/api/chat",
    "/api/generate",
    "/v1/chat/completions",
    "/v1/completions",
})
_HOP_HEADERS: frozenset[str] = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    JOB_HEADER.lower(),
})
SCHEDULER = web.AppKey("scheduler", Scheduler)
SESSION = web.AppKey("session", aiohttp.ClientSession)


def settings_from_env() -> GatewaySettings:
    """Read gateway settings from the environment, falling back to GatewaySettings defaults."""
    base = GatewaySettings()
    env = os.environ.get
    shared_gpu = env("GATEWAY_SHARED_GPU", "true").strip().lower() not in {"0", "false", "no"}
    return GatewaySettings(
        upstream_url=env("OLLAMA_UPSTREAM_URL", base.upstream_url).rstrip("/"),
        shared_gpu=shared_gpu,
        idle_before_job_s=float(env("GATEWAY_IDLE_BEFORE_JOB_S", str(base.idle_before_job_s))),
        lease_ttl_s=float(env("GATEWAY_LEASE_TTL_S", str(base.lease_ttl_s))),
    )


async def _forward(request: web.Request) -> web.StreamResponse:
    """Send the request to Ollama unchanged and stream the answer back."""
    upstream_url = request.app[SCHEDULER].settings.upstream_url
    # Lower-case compare: this drops the job header, so Ollama never sees it.
    headers = {n: v for n, v in request.headers.items() if n.lower() not in _HOP_HEADERS}
    body = await request.read()
    url = f"{upstream_url}{request.rel_url}"
    response: web.StreamResponse | None = None
    try:
        async with request.app[SESSION].request(
            request.method, url, headers=headers, data=body or None
        ) as upstream:
            response = web.StreamResponse(
                status=upstream.status,
                headers={n: v for n, v in upstream.headers.items() if n.lower() not in _HOP_HEADERS},
            )
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response
    except aiohttp.ClientConnectionError as exc:
        if response is not None and response.prepared:
            raise
        return web.json_response({"error": f"Ollama is unreachable: {exc}"}, status=502)


async def proxy(request: web.Request) -> web.StreamResponse:
    """Queue model-generation requests (chat queue, or the job lease holder); pass the rest through."""
    if request.method != "POST" or request.path not in QUEUED_PATHS:
        return await _forward(request)
    scheduler = request.app[SCHEDULER]
    job_id = request.headers.get(JOB_HEADER, "").strip()
    if not job_id:
        async with scheduler.chat_slot():
            return await _forward(request)
    try:
        async with scheduler.job_slot(job_id):
            return await _forward(request)
    except LeaseError as exc:
        return web.json_response({"error": str(exc)}, status=409)


async def status(request: web.Request) -> web.Response:
    """Report the chat queue and the job lease."""
    return web.json_response(request.app[SCHEDULER].status())


async def wait_for_chat(request: web.Request) -> web.Response:
    """Answer 204 once no job holds chat; Open WebUI's queue filter waits here."""
    await request.app[SCHEDULER].wait_for_chat()
    return web.Response(status=204)


async def take_lease(request: web.Request) -> web.Response:
    """Ask for the job lease: 200 when granted, 409 with the reason when not."""
    body = await request.json()
    job_id = str(body.get("job_id", "")).strip()
    if not job_id:
        raise web.HTTPBadRequest(text="job_id is required.")
    granted, reason = request.app[SCHEDULER].try_lease(job_id)
    return web.json_response({"granted": granted, "reason": reason}, status=200 if granted else 409)


async def renew_lease(request: web.Request) -> web.Response:
    """Keep the lease alive: 200, or 404 if this job does not hold it."""
    if not request.app[SCHEDULER].renew(request.match_info["job_id"]):
        raise web.HTTPNotFound(text="This job does not hold the lease.")
    return web.json_response({"renewed": True})


async def release_lease(request: web.Request) -> web.Response:
    """Give the lease back: 204, or 404 if this job does not hold it."""
    if not await request.app[SCHEDULER].release(request.match_info["job_id"]):
        raise web.HTTPNotFound(text="This job does not hold the lease.")
    return web.Response(status=204)


async def _session_ctx(app: web.Application) -> AsyncIterator[None]:
    # No total timeout: a held or long generation must never be cut off by the gateway.
    app[SESSION] = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None), auto_decompress=False
    )
    yield
    await app[SESSION].close()


def create_app(settings: GatewaySettings | None = None, scheduler: Scheduler | None = None) -> web.Application:
    """Build the gateway application."""
    app = web.Application(client_max_size=1024**3)
    app[SCHEDULER] = scheduler or Scheduler(settings or settings_from_env())
    app.cleanup_ctx.append(_session_ctx)
    app.router.add_get("/gateway/status", status)
    app.router.add_post("/gateway/chat/wait", wait_for_chat)
    app.router.add_post("/gateway/lease", take_lease)
    app.router.add_post("/gateway/lease/{job_id}/renew", renew_lease)
    app.router.add_delete("/gateway/lease/{job_id}", release_lease)
    app.router.add_route("*", "/{tail:.*}", proxy)
    return app


def main() -> None:
    """Serve on all interfaces inside the Compose network; the port is not published."""
    # handler_cancellation: when a user stops a chat, the held or running request is dropped too.
    web.run_app(
        create_app(),
        host="0.0.0.0",
        port=int(os.environ.get("GATEWAY_PORT", "11434")),
        handler_cancellation=True,
    )


if __name__ == "__main__":
    main()
