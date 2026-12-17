"""HTTP server of the report page and job service. Run with ``python -m webapp.server``."""

from __future__ import annotations

import html
import os
import re
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiohttp import web
from plotly.offline import get_plotlyjs

from gateway.client import GatewayClient
from monkey_core.ports import LLMProvider
from monkey_core.provenance import ProvenanceRecord
from webapp.control import control_socket, create_control_app
from webapp.executor import ExecutorSettings, LocalExecutor, Progress
from webapp.jobs import Job, JobStore, LimitError, Limits, NewJob
from webapp.notes import NoteSync
from webapp.openwebui_api import Account, OpenWebUIClient, OpenWebUIError, SignInError
from webapp.pipeline import PRESETS, REPORT_POLICY
from webapp.provenance_view import render_provenance
from webapp.runner import JobRunner
from webapp.sessions import LOGIN_COOKIE, SignedInAccounts

__all__ = ["REQUEST_HEADER", "Config", "create_app", "main"]

REQUEST_HEADER = "X-Monkey-Request"
_INDEX = Path(__file__).with_name("index.html")
_FILES = {
    "report": ("_report.html", "text/html"),
    "provenance": ("_provenance.json", "application/json"),
    "bundle": ("_provenance.zip", "application/zip"),
    "review": ("_review.html", "text/html"),  # made by scripts/admin.py check-report
}


@dataclass
class Config:
    """Server settings, read from the environment."""

    webui_url: str = "http://open-webui:8080"
    jobs_dir: str = "./.monkey_jobs"
    control_socket: str = ""  # where scripts/admin.py manages jobs; empty turns it off
    executor: ExecutorSettings = field(default_factory=ExecutorSettings)
    limits: Limits = field(default_factory=Limits)

    @classmethod
    def from_env(cls) -> Config:
        """Build the configuration from environment variables, falling back to defaults."""
        base = cls()
        env = os.environ.get
        return cls(
            webui_url=env("OPENWEBUI_BASE_URL", base.webui_url),
            jobs_dir=env("MONKEY_JOBS_DIR", base.jobs_dir),
            control_socket=env("MONKEY_CONTROL_SOCKET", base.control_socket),
            executor=ExecutorSettings(
                ollama_url=env("OLLAMA_BASE_URL", base.executor.ollama_url),
                synthesis_model=env("SYNTHESIS_MODEL", base.executor.synthesis_model),
                fast_model=env("FAST_CHUNK_MODEL", base.executor.fast_model),
                num_ctx=int(env("NUM_CTX", str(base.executor.num_ctx))),
                cache_dir=env("MONKEY_CACHE_DIR", base.executor.cache_dir),
                lexicon_dir=env("MONKEY_LEXICON_DIR", base.executor.lexicon_dir),
                code_version=env("MONKEY_CODE_VERSION", base.executor.code_version),
            ),
            limits=Limits(
                max_documents=int(env("JOB_MAX_DOCUMENTS", str(base.limits.max_documents))),
                max_characters=int(env("JOB_MAX_CHARACTERS", str(base.limits.max_characters))),
                max_waiting=int(env("JOB_MAX_WAITING", str(base.limits.max_waiting))),
                max_active_per_user=int(
                    env("JOB_MAX_ACTIVE_PER_USER", str(base.limits.max_active_per_user))
                ),
                max_run_s=float(env("JOB_MAX_RUN_S", str(base.limits.max_run_s))),
            ),
        )


STORE = web.AppKey("store", JobStore)
WEBUI = web.AppKey("webui", OpenWebUIClient)
ACCOUNTS = web.AppKey("accounts", SignedInAccounts)
RUNNER = web.AppKey("runner", JobRunner)
NOTES = web.AppKey("notes", NoteSync)
Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


@web.middleware
async def _guard(request: web.Request, handler: Handler) -> web.StreamResponse:
    """Refuse cross-site changes, turn known errors into plain messages, and disable caching."""
    if request.method not in ("GET", "HEAD") and request.headers.get(REQUEST_HEADER) is None:
        # Browsers never let another site's page send a custom header here without permission.
        raise web.HTTPForbidden(text="This request did not come from the report page.")
    try:
        response = await handler(request)
    except SignInError as exc:
        raise web.HTTPUnauthorized(text=str(exc)) from exc
    except LimitError as exc:
        raise web.HTTPConflict(text=str(exc)) from exc
    except OpenWebUIError as exc:
        raise web.HTTPBadGateway(text=str(exc)) from exc
    response.headers["Cache-Control"] = "no-store"
    return response


async def _account(request: web.Request) -> Account:
    """Return the account of the browser's Open WebUI login; raise SignInError without one."""
    return await request.app[ACCOUNTS].account(request.cookies.get(LOGIN_COOKIE, ""))


async def _body(request: web.Request) -> dict[str, Any]:
    """Return the request body as a JSON object."""
    try:
        body: Any = await request.json()
    except ValueError:
        raise web.HTTPBadRequest(text="The request is not valid JSON.") from None
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="The request is not valid JSON.")
    return body


async def _job(request: web.Request) -> tuple[Account, Job]:
    """Return the account and the requested job; a job the user may not see does not exist."""
    account = await _account(request)
    job = request.app[STORE].get(int(request.match_info["number"]))
    if job is None or (job.owner_id != account.user_id and not account.is_admin):
        raise web.HTTPNotFound(text="Job not found. It may have been deleted.")
    return account, job


def _position(app: web.Application, job: Job) -> int | None:
    """Return the job's place among the waiting jobs, starting at 1."""
    waiting = [queued.number for queued in app[STORE].queue() if queued.state == "waiting"]
    return waiting.index(job.number) + 1 if job.number in waiting else None


def _path(app: web.Application, job: Job, kind: str) -> Path:
    """Return where one of a job's finished files is stored."""
    suffix, _ = _FILES[kind]
    return app[STORE].folder(job.number) / "output" / f"{job.stem}{suffix}"


def _describe(app: web.Application, job: Job, account: Account) -> dict[str, Any]:
    """Describe a job to its owner or an admin."""
    preset = PRESETS[job.preset]
    progress: Progress | None = app[RUNNER].progress.get(job.number)
    info: dict[str, Any] = {
        "number": job.number,
        "job": job.label,
        "title": preset.title,
        "knowledge_base": job.kb_name,
        "state": job.state,
        "message": job.message or (progress.message if progress is not None else ""),
        "position": _position(app, job),
        "step": progress.step if progress is not None else -1,
        "steps": [step.title for step in preset.steps],
        "failed_steps": list(job.failed_steps),
        "files": [kind for kind in _FILES if job.stem and _path(app, job, kind).is_file()],
        "documents": job.documents,
        "characters": job.characters,
        "submitted_at": job.submitted_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "mine": job.owner_id == account.user_id,
        "in_notes": bool(job.note_id),
    }
    if account.is_admin:
        info["owner"] = job.owner_name
        info["disk_bytes"] = app[STORE].disk_bytes(job.number)
    return info


async def index(request: web.Request) -> web.StreamResponse:
    """Serve the single page."""
    return web.FileResponse(_INDEX)


async def logo(request: web.Request) -> web.StreamResponse:
    """Serve the logo, used as page header and tab icon."""
    return web.FileResponse(_INDEX.with_name("logo.jpg"))


async def presets(request: web.Request) -> web.Response:
    """Describe the available report types."""
    return web.json_response(
        [
            {
                "id": key,
                "title": preset.title,
                "description": preset.description,
                "steps": [step.title for step in preset.steps],
                "needs_question": preset.needs_question,
                "uses_topic": preset.uses_topic,
                "single": preset.single,
                "terms": preset.terms,
                "needs_terms": preset.needs_terms,
                "compares": preset.compares,
            }
            for key, preset in PRESETS.items()
        ]
    )


async def who_am_i(request: web.Request) -> web.Response:
    """Describe the signed-in user."""
    account = await _account(request)
    return web.json_response({"name": account.name, "is_admin": account.is_admin})


async def knowledge(request: web.Request) -> web.Response:
    """List the knowledge bases the user can read."""
    account = await _account(request)
    bases = await request.app[WEBUI].knowledge_bases(account.token)
    return web.json_response([{"id": base.id, "name": base.name} for base in bases])


async def queue(request: web.Request) -> web.Response:
    """List running and waiting jobs; other users' jobs show only number, type and state."""
    app = request.app
    account = await _account(request)
    return web.json_response(
        [
            {
                "job": job.label,
                "title": PRESETS[job.preset].title,
                "state": job.state,
                "position": _position(app, job),
                "mine": job.owner_id == account.user_id,
            }
            for job in app[STORE].queue()
        ]
    )


async def list_jobs(request: web.Request) -> web.Response:
    """List the user's own jobs, or every job and the disk use for an admin."""
    app = request.app
    account = await _account(request)
    store = app[STORE]
    jobs = store.list_jobs(None if account.is_admin else account.user_id)
    payload: dict[str, Any] = {"jobs": [_describe(app, job, account) for job in jobs], "disk": None}
    if account.is_admin:
        payload["disk"] = {
            "jobs_bytes": sum(store.disk_bytes(job.number) for job in jobs),
            "free_bytes": shutil.disk_usage(store.root).free,
        }
    return web.json_response(payload)


async def sync_notes(request: web.Request) -> web.Response:
    """Match the user's reports with their Open WebUI notes.

    Open WebUI's page calls this in the background (openwebui/loader.js), so it is a plain GET;
    repeating it changes nothing.
    """
    account = await _account(request)
    scheme = "https" if request.headers.get("X-Forwarded-Proto") == "https" else request.scheme
    await request.app[NOTES].sync(account, f"{scheme}://{request.host}")
    return web.Response(status=204)


def _words(body: dict[str, Any], name: str) -> list[str]:
    """Return a list of texts from the body, without empty or repeated ones."""
    value = body.get(name) or []
    if not isinstance(value, list):
        raise web.HTTPBadRequest(text=f"{name} must be a list.")
    return list(dict.fromkeys(text for item in value if (text := str(item).strip())))


async def _sources(
    app: web.Application, account: Account, body: dict[str, Any], compares: bool
) -> tuple[str, list[tuple[str, str]]]:
    """Return a name for the chosen documents and the (group, file id) of each one."""
    bases = {base.id: base for base in await app[WEBUI].knowledge_bases(account.token)}
    wanted = _words(body, "knowledge_ids")
    files = _words(body, "file_ids")
    if any(key not in bases for key in wanted) or (not wanted and not files):
        raise web.HTTPBadRequest(text="Choose a knowledge base.")
    if compares and (len(wanted) != 2 or files):
        raise web.HTTPBadRequest(text="Choose two knowledge bases to compare.")
    names: list[str] = []
    chosen: dict[str, str] = {}
    for key in wanted:
        base = bases[key]
        group = base.name if base.name not in names else f"{base.name} ({len(names) + 1})"
        names.append(group)
        for file_id in await app[WEBUI].file_ids(base, account.token):
            chosen.setdefault(file_id, group)
    if files:
        names.append("chat files")
    for file_id in files:
        chosen.setdefault(file_id, "chat files")
    if compares and len(set(chosen.values())) != 2:
        raise web.HTTPBadRequest(text="Both knowledge bases hold the same documents.")
    return " and ".join(names), [(group, file_id) for file_id, group in chosen.items()]


async def create_job(request: web.Request) -> web.Response:
    """Copy the chosen documents with the user's own access and queue a report."""
    app = request.app
    account = await _account(request)
    body = await _body(request)
    key = str(body.get("preset") or "")
    preset = PRESETS.get(key)
    if preset is None:
        raise web.HTTPBadRequest(text="Choose a report type.")
    question = str(body.get("research_question") or "").strip()
    if preset.needs_question and not question:
        raise web.HTTPBadRequest(text="Enter a research question.")
    topic = str(body.get("topic") or "").strip()
    terms = _words(body, "terms")
    if preset.needs_terms and not terms:
        raise web.HTTPBadRequest(text=f"Enter a list: {preset.terms}.")
    store = app[STORE]
    store.check_limits(account.user_id)
    name, files = await _sources(app, account, body, preset.compares)
    with store.staging() as staged:
        documents, characters = await app[WEBUI].copy_documents(
            files, account.token, staged, store.limits
        )
        job = store.create(
            NewJob(
                owner_id=account.user_id,
                owner_name=account.name,
                preset=key,
                kb_name=name,
                research_question=question if preset.needs_question else "",
                topic=topic if preset.uses_topic else "",
                uses_gpu=preset.uses_gpu,
                documents=documents,
                characters=characters,
                terms=tuple(terms) if preset.terms else (),
            ),
            staged,
        )
    app[RUNNER].wake()
    return web.json_response(_describe(app, job, account), status=201)


async def job_status(request: web.Request) -> web.Response:
    """Describe one job."""
    app = request.app
    account, job = await _job(request)
    return web.json_response(_describe(app, job, account))


async def cancel_job(request: web.Request) -> web.Response:
    """Stop a waiting or running job and keep its record."""
    app = request.app
    account, job = await _job(request)
    if job.owner_id == account.user_id:
        reason = "Cancelled by the user."
    else:
        reason = "Cancelled by an administrator."
    await app[RUNNER].cancel(job.number, reason)
    fresh = app[STORE].get(job.number) or job
    return web.json_response(_describe(app, fresh, account))


async def delete_job(request: web.Request) -> web.Response:
    """Stop the job if needed, then delete it and its files for good."""
    account, job = await _job(request)
    await request.app[RUNNER].cancel(job.number, "Deleted.")
    request.app[STORE].delete(job, deleted_by=f"{account.name} <{account.email}>")
    return web.Response(status=204)


def _finished(request: web.Request, job: Job, kind: str) -> tuple[Path, str]:
    """Return the path and content type of one of a finished job's files."""
    path = _path(request.app, job, kind)
    if job.state != "done" or not path.is_file():
        raise web.HTTPNotFound(text="This job has no such file.")
    _, content_type = _FILES[kind]
    return path, content_type


_CHART_LINK = re.compile(r"&lt;script(?:(?!&gt;).)*?https://cdn\.plot\.ly/(?:(?!&gt;).)*?&gt;&lt;/script&gt;")


def with_built_in_charts(page: str) -> str:
    """Reports made before 1.03 fetched the chart library from a website; show them with the built-in one."""
    if not _CHART_LINK.search(page):
        return page
    script = html.escape(f"<script>{get_plotlyjs()}</script>")
    return _CHART_LINK.sub(lambda _: script, page)


async def report(request: web.Request) -> web.StreamResponse:
    """Show a finished report, sandboxed so it cannot act as the signed-in user."""
    _, job = await _job(request)
    path, content_type = _finished(request, job, "report")
    return web.Response(
        text=with_built_in_charts(path.read_text(encoding="utf-8")),
        content_type=content_type,
        headers={"Content-Security-Policy": f"sandbox allow-scripts; {REPORT_POLICY}"},
    )


async def provenance(request: web.Request) -> web.StreamResponse:
    """Show the readable provenance, rendered from the JSON record."""
    _, job = await _job(request)
    path, _ = _finished(request, job, "provenance")
    record = ProvenanceRecord.model_validate_json(path.read_bytes())
    return web.Response(
        text=render_provenance(record),
        content_type="text/html",
        headers={"Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'"},
    )


async def review(request: web.Request) -> web.StreamResponse:
    """Show the private review page of a checked report."""
    _, job = await _job(request)
    path, content_type = _finished(request, job, "review")
    return web.Response(
        text=path.read_text(encoding="utf-8"),
        content_type=content_type,
        headers={"Content-Security-Policy": "sandbox allow-modals; default-src 'none'; style-src 'unsafe-inline'"},
    )


async def download(request: web.Request) -> web.StreamResponse:
    """Download the report, the provenance JSON or the provenance zip."""
    _, job = await _job(request)
    path, content_type = _finished(request, job, request.match_info["kind"])
    response = web.FileResponse(path)
    response.headers["Content-Type"] = content_type
    response.headers["Content-Disposition"] = f'attachment; filename="{path.name}"'
    return response


async def error_log(request: web.Request) -> web.StreamResponse:
    """Show the error log of a failed or cancelled job."""
    _, job = await _job(request)
    path = request.app[STORE].folder(job.number) / "error.log"
    if not path.is_file():
        raise web.HTTPNotFound(text="This job has no error log.")
    return web.Response(text=path.read_text(encoding="utf-8"))


async def _services(app: web.Application) -> AsyncIterator[None]:
    """Run the queue while the app is up, then shut down the services."""
    await app[RUNNER].start()
    yield
    await app[RUNNER].stop()
    await app[RUNNER].gateway.aclose()
    await app[WEBUI].aclose()
    app[STORE].close()


def create_app(
    config: Config | None = None,
    llm: LLMProvider | None = None,
    gateway: GatewayClient | None = None,
) -> web.Application:
    """Build the application; tests may replace the language model and the gateway client."""
    cfg = config or Config.from_env()
    app = web.Application(middlewares=[_guard])
    app[STORE] = JobStore(cfg.jobs_dir, cfg.limits)
    app[WEBUI] = OpenWebUIClient(cfg.webui_url)
    app[ACCOUNTS] = SignedInAccounts(app[WEBUI])
    app[NOTES] = NoteSync(app[STORE], app[WEBUI])
    app[RUNNER] = JobRunner(
        app[STORE],
        LocalExecutor(cfg.executor, llm),
        gateway or GatewayClient(cfg.executor.ollama_url),
    )
    app.cleanup_ctx.append(_services)
    if cfg.control_socket:
        control = create_control_app(app[STORE], app[RUNNER])
        app.cleanup_ctx.append(lambda _: control_socket(control, Path(cfg.control_socket)))
    number = r"{number:\d{1,9}}"
    add = app.router.add_route
    add("GET", "/", index)
    add("GET", "/logo.jpg", logo)
    add("GET", "/api/presets", presets)
    add("GET", "/api/session", who_am_i)
    add("GET", "/api/knowledge", knowledge)
    add("GET", "/api/queue", queue)
    add("GET", "/api/notes", sync_notes)
    add("GET", "/api/jobs", list_jobs)
    add("POST", "/api/jobs", create_job)
    add("GET", f"/api/jobs/{number}", job_status)
    add("DELETE", f"/api/jobs/{number}", delete_job)
    add("POST", f"/api/jobs/{number}/cancel", cancel_job)
    add("GET", f"/jobs/{number}/report", report)
    add("GET", f"/jobs/{number}/provenance", provenance)
    add("GET", f"/jobs/{number}/review", review)
    add("GET", f"/jobs/{number}/errors", error_log)
    add("GET", f"/jobs/{number}/files/{{kind:report|provenance|bundle}}", download)
    return app


def main() -> None:
    """Serve on all container interfaces; compose publishes the port."""
    web.run_app(create_app(), host="0.0.0.0", port=int(os.environ.get("REPORT_PORT", "8090")))


if __name__ == "__main__":
    main()
