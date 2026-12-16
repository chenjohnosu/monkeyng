"""Job administration from the PC itself: a Unix socket inside the container, never on the network."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from aiohttp import web

from webapp.jobs import Job, JobStore
from webapp.runner import JobRunner

__all__ = ["control_socket", "create_control_app"]

_STORE = web.AppKey("store", JobStore)
_RUNNER = web.AppKey("runner", JobRunner)
_BY = "administrator (command line)"


def _job(request: web.Request) -> Job:
    job = request.app[_STORE].get(int(request.match_info["number"]))
    if job is None:
        raise web.HTTPNotFound(text="There is no such job.")
    return job


async def _list(request: web.Request) -> web.Response:
    store = request.app[_STORE]
    keys = ("number", "state", "preset", "owner_name", "kb_name", "submitted_at", "message")
    return web.json_response(
        [{**{key: getattr(job, key) for key in keys}, "disk_bytes": store.disk_bytes(job.number)}
         for job in store.list_jobs()]
    )


async def _cancel(request: web.Request) -> web.Response:
    job = _job(request)
    if job.state not in ("waiting", "running"):
        raise web.HTTPConflict(text=f"{job.label} is not waiting or running.")
    await request.app[_RUNNER].cancel(job.number, "Cancelled by an administrator.")
    return web.Response(status=204)


async def _delete(request: web.Request) -> web.Response:
    job = _job(request)
    await request.app[_RUNNER].cancel(job.number, "Deleted.")
    request.app[_STORE].delete(job, deleted_by=_BY)
    return web.Response(status=204)


def create_control_app(store: JobStore, runner: JobRunner) -> web.Application:
    """Build the administration interface around the running queue."""
    app = web.Application()
    app[_STORE], app[_RUNNER] = store, runner
    app.router.add_get("/jobs", _list)
    app.router.add_post(r"/jobs/{number:\d{1,9}}/cancel", _cancel)
    app.router.add_delete(r"/jobs/{number:\d{1,9}}", _delete)
    return app


async def control_socket(app: web.Application, path: Path) -> AsyncIterator[None]:
    """Serve the interface on a socket that only the service's own system user can open."""
    path.unlink(missing_ok=True)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.UnixSite(runner, path).start()
    path.chmod(0o600)
    yield
    await runner.cleanup()
