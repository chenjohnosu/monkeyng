"""End-to-end tests of the report page's server: sign-in, jobs, files, access and deletion."""

from __future__ import annotations

import asyncio
import html
import io
import json
import re
import zipfile
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import pytest
from aiohttp import ClientResponse, CookieJar
from aiohttp.test_utils import TestClient, TestServer

from gateway.scheduler import GatewaySettings, Scheduler
from gateway.server import create_app as create_gateway
from monkey_core.sentiment import DocumentSentiment
from tests.fakes import FakeLLMProvider
from tests.fakes.fake_openwebui import FakeOpenWebUI
from webapp.executor import ExecutorSettings
from webapp.jobs import Limits
from webapp.server import REQUEST_HEADER, STORE, Config, create_app, with_built_in_charts

CHANGE = {REQUEST_HEADER: "1"}
QUICK = {"preset": "quick", "knowledge_ids": ["kb1"]}
RATIONALE = "RATIONALE <script>alert(1)</script>"


@dataclass
class Site:
    """The report server with the services around it."""

    server: TestServer
    webui: FakeOpenWebUI
    scheduler: Scheduler
    root: Path
    clients: list[TestClient[Any, Any]]

    async def browser(self, name: str = "") -> TestClient[Any, Any]:
        """Return a separate browser, signed in to Open WebUI if a name is given."""
        client: TestClient[Any, Any] = TestClient(self.server, cookie_jar=CookieJar(unsafe=True))
        self.clients.append(client)
        if name:
            cookies = {"token": f"tok-{name}"}  # what Open WebUI sets for every port of the host
            client.session.cookie_jar.update_cookies(cookies, self.server.make_url("/"))
        return client


@pytest.fixture
async def site(tmp_path: Path, lexicon_dir: Path) -> AsyncIterator[Site]:
    llm = FakeLLMProvider()
    llm.set_structured_factory(
        DocumentSentiment,
        lambda _: DocumentSentiment(
            overall_polarity="negative",
            overall_score=-0.4,
            confidence=0.9,
            rationale=RATIONALE,
            aspects=[],
        ),
    )
    webui = FakeOpenWebUI()
    scheduler = Scheduler(GatewaySettings(idle_before_job_s=0.0, poll_s=0.01))
    async with TestServer(webui.app) as web, TestServer(create_gateway(scheduler=scheduler)) as gate:
        config = Config(
            webui_url=str(web.make_url("/")),
            jobs_dir=str(tmp_path / "jobs"),
            executor=ExecutorSettings(
                ollama_url=str(gate.make_url("/")),
                cache_dir=str(tmp_path / "cache"),
                lexicon_dir=str(lexicon_dir),
                code_version="abc123",
            ),
            limits=Limits(max_documents=1),
        )
        server = TestServer(create_app(config, llm=llm))
        async with server:
            site = Site(server, webui, scheduler, tmp_path / "jobs", [])
            yield site
            for client in site.clients:
                await client.session.close()


async def _submit(client: TestClient[Any, Any], body: dict[str, Any] | None = None) -> int:
    response = await client.post("/api/jobs", json=body or QUICK, headers=CHANGE)
    assert response.status == 201, await response.text()
    return int((await response.json())["number"])


async def _finish(client: TestClient[Any, Any], number: int) -> dict[str, Any]:
    for _ in range(400):
        job: dict[str, Any] = await (await client.get(f"/api/jobs/{number}")).json()
        if job["state"] not in ("waiting", "running"):
            break
        await asyncio.sleep(0.05)
    assert job["state"] == "done", job
    return job


async def _text(response: ClientResponse, status: int = 200) -> str:
    text = await response.text()
    assert response.status == status, text
    return text


async def test_a_report_with_its_provenance_from_start_to_finish(site: Site) -> None:
    ann = await site.browser("ann")
    assert await (await ann.get("/api/session")).json() == {"name": "Ann", "is_admin": False}
    bases = await (await ann.get("/api/knowledge")).json()
    assert bases == [{"id": "kb1", "name": "Interviews"}]
    job = await _finish(ann, await _submit(ann))
    assert (job["job"], job["knowledge_base"], job["documents"]) == ("J0001", "Interviews", 1)
    assert job["files"] == ["report", "provenance", "bundle"]
    assert job["failed_steps"] == []
    assert "owner" not in job

    page = await ann.get("/jobs/1/report")
    report = await _text(page)
    assert page.headers["Content-Security-Policy"].startswith("sandbox allow-scripts; default-src 'none'")
    assert "default-src 'none'" in report, "a downloaded report must not connect anywhere either"
    assert "Plotly.newPlot" in report
    assert not re.search(r"src=(&quot;|[\"'])https?:", report)
    assert page.headers["Cache-Control"] == "no-store"
    assert "Interviews: Quick look" in report
    assert "J0001" in report

    view = await ann.get("/jobs/1/provenance")
    readable = await _text(view)
    assert view.headers["Content-Security-Policy"].startswith("sandbox;")
    assert "Provenance of J0001" in readable
    assert "abc123" in readable
    assert "a.docx" in readable

    download = await ann.get("/jobs/1/files/provenance")
    record = json.loads(await _text(download))
    assert record["job"] == "J0001"
    assert [m["role"] for m in record["models"]] == ["synthesis", "fast"]
    assert download.headers["Content-Disposition"].endswith('_J0001_quick_provenance.json"')
    bundle = await ann.get("/jobs/1/files/bundle")
    with zipfile.ZipFile(io.BytesIO(await bundle.read())) as archive:
        assert archive.read("originals/001.docx") == b"ORIGINAL"
    await _text(await ann.get("/jobs/1/errors"), 404)


async def test_the_open_webui_login_is_required_and_not_stored(site: Site) -> None:
    visitor = await site.browser()
    await _text(await visitor.get("/"))
    await _text(await visitor.get("/api/presets"))
    for path in ("/api/session", "/api/knowledge", "/api/queue", "/api/jobs", "/jobs/1/report"):
        assert "Sign in to Open WebUI" in await _text(await visitor.get(path), 401)
    login = {"email": "ann@x.test", "password": "pw"}
    await _text(await visitor.post("/api/session", json=login, headers=CHANGE), 405)
    await _text(await (await site.browser("nobody")).get("/api/jobs"), 401)

    ann = await site.browser("ann")
    await _submit(ann)
    stored = b"".join(p.read_bytes() for p in site.root.rglob("*") if p.is_file())
    assert b"tok-ann" not in stored
    ann.session.cookie_jar.clear()  # signing out of Open WebUI deletes the cookie
    await _text(await ann.get("/api/jobs"), 401)
    ann.session.cookie_jar.update_cookies({"token": "tok-bob"}, site.server.make_url("/"))
    assert (await (await ann.get("/api/session")).json())["name"] == "Bob"
    assert (await (await ann.get("/api/jobs")).json())["jobs"] == []


async def test_changes_from_other_sites_are_refused(site: Site) -> None:
    ann = await site.browser("ann")
    await _text(await ann.post("/api/jobs", json=QUICK), 403)
    await _text(await ann.delete("/api/jobs/1"), 403)


async def test_submissions_are_checked(site: Site) -> None:
    ann = await site.browser("ann")
    for body, status in (
        ({"preset": "nope", "knowledge_ids": ["kb1"]}, 400),
        ({"preset": "interview", "knowledge_ids": ["kb1"]}, 400),
        ({"preset": "quick", "knowledge_ids": ["kb2"]}, 400),  # exists, but Ann cannot read it
        ({"preset": "quick"}, 400),
        ({"preset": "quick", "knowledge_ids": "kb1"}, 400),
        ({"preset": "categories", "knowledge_ids": ["kb1"], "terms": [" ", ""]}, 400),
        ({"preset": "comparison", "knowledge_ids": ["kb1", "kb1"]}, 400),
        ([], 400),
    ):
        await _text(await ann.post("/api/jobs", json=body, headers=CHANGE), status)
    await _text(await ann.post("/api/jobs", data=b"{", headers=CHANGE), 400)
    site.webui.files["kb1"].append({"id": "f9", "filename": "z.md", "text": "More."})
    refused = await ann.post("/api/jobs", json=QUICK, headers=CHANGE)
    assert "at most 1" in await _text(refused, 409)
    assert (await (await ann.get("/api/jobs")).json())["jobs"] == []
    assert not list(site.root.glob("J*"))


async def test_users_see_only_their_own_jobs_and_admins_see_all(site: Site) -> None:
    ann, bob, root = [await site.browser(name) for name in ("ann", "bob", "root")]
    async with site.scheduler.chat_slot():  # chat is busy, so both jobs wait
        first = await _submit(ann)
        second = await _submit(bob, {"preset": "quick", "knowledge_ids": ["kb2"]})
        queue = await (await bob.get("/api/queue")).json()
        assert [(q["job"], q["position"], q["mine"]) for q in queue] == [
            ("J0001", 1, False),
            ("J0002", 2, True),
        ]
        assert "Interviews" not in json.dumps(queue)
        mine = (await (await bob.get("/api/jobs")).json())["jobs"]
        assert [j["number"] for j in mine] == [second]
        for request in (
            bob.get(f"/api/jobs/{first}"),
            bob.post(f"/api/jobs/{first}/cancel", headers=CHANGE),
            bob.delete(f"/api/jobs/{first}", headers=CHANGE),
        ):
            await _text(await request, 404)
        everything = await (await root.get("/api/jobs")).json()
        assert [j["owner"] for j in everything["jobs"]] == ["Bob", "Ann"]
        assert everything["disk"]["jobs_bytes"] > 0
        assert everything["disk"]["free_bytes"] > 0
        cancelled = await root.post(f"/api/jobs/{first}/cancel", headers=CHANGE)
        assert (await cancelled.json())["message"] == "Cancelled by an administrator."
    assert "Cancelled by an administrator" in await _text(await ann.get(f"/jobs/{first}/errors"))
    await _finish(bob, second)
    await _text(await ann.get(f"/jobs/{second}/report"), 404)
    await _text(await root.get(f"/jobs/{second}/report"))


async def test_a_running_job_does_not_count_in_the_waiting_positions(site: Site) -> None:
    ann = await site.browser("ann")
    async with site.scheduler.chat_slot():
        first, second = await _submit(ann), await _submit(ann)
        site.server.app[STORE].mark_running(first)
        queue = await (await ann.get("/api/queue")).json()
        assert [(q["state"], q["position"]) for q in queue] == [("running", None), ("waiting", 1)]
        site.server.app[STORE].mark_ended(first, "failed", "test")
    await _finish(ann, second)


async def test_deleting_a_waiting_and_a_finished_job(site: Site) -> None:
    ann = await site.browser("ann")
    done = await _submit(ann)
    await _finish(ann, done)
    async with site.scheduler.chat_slot():
        waiting = await _submit(ann)
        for number in (waiting, done):
            assert (await ann.delete(f"/api/jobs/{number}", headers=CHANGE)).status == 204
    assert (await (await ann.get("/api/jobs")).json())["jobs"] == []
    assert not list(site.root.glob("J*"))
    audit = (site.root / "audit.log").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["job"] for line in audit] == ["J0002", "J0001"]
    assert json.loads(audit[0])["deleted_by"] == "Ann <ann@x.test>"


async def test_a_finished_report_goes_to_notes_and_is_deleted_there(site: Site) -> None:
    ann, bob, root = await site.browser("ann"), await site.browser("bob"), await site.browser("root")
    number = await _submit(ann)
    job = await _finish(ann, number)
    assert (job["mine"], job["in_notes"]) == (True, False)
    nobody = await site.browser()
    assert (await nobody.get("/api/notes")).status == 401
    for other in (bob, root):
        assert (await other.get("/api/notes")).status == 204
    assert site.webui.notes == {}

    # Open WebUI's page asks in the background and cannot send the page's own header.
    response = await ann.get("/api/notes")
    assert response.status == 204
    assert response.headers["Cache-Control"] == "no-store"
    [note] = site.webui.notes.values()
    text = note["data"]["content"]["md"]
    address = str(site.server.make_url(f"/jobs/{number}/report"))
    assert f"({address}#reports)" in text
    assert "a.docx" in text
    assert "RATIONALE &lt;script>" in text
    assert "<script" not in text
    job = await (await ann.get(f"/api/jobs/{number}")).json()
    assert job["in_notes"] is True
    seen = await (await root.get(f"/api/jobs/{number}")).json()
    assert (seen["mine"], seen["in_notes"]) == (False, True)

    site.webui.notes_status = 500
    assert (await ann.get("/api/notes")).status == 502
    assert (await ann.get(f"/api/jobs/{number}")).status == 200
    site.webui.notes_status = 200
    site.webui.notes.clear()
    assert (await ann.get("/api/notes")).status == 204
    assert (await ann.get(f"/api/jobs/{number}")).status == 404
    assert not (site.root / f"J{number:04d}").exists()


async def test_the_private_review_opens_only_for_its_owner(site: Site) -> None:
    ann, bob = await site.browser("ann"), await site.browser("bob")
    await _finish(ann, await _submit(ann))
    await _text(await ann.get("/jobs/1/review"), 404)
    report = next(site.root.rglob("*_report.html"))
    report.with_name(report.name.replace("_report.", "_review.")).write_text("quotes", encoding="utf-8")
    page = await ann.get("/jobs/1/review")
    assert await _text(page) == "quotes"
    assert page.headers["Content-Security-Policy"].startswith("sandbox")
    assert "review" in (await (await ann.get("/api/jobs/1")).json())["files"]
    await _text(await bob.get("/jobs/1/review"), 404)


def test_older_reports_get_the_built_in_chart_library() -> None:
    figure = go.Figure().to_html(include_plotlyjs="cdn")
    old = f'<iframe srcdoc="{html.escape(figure)}"></iframe><p>text</p>'
    shown = with_built_in_charts(old)
    assert "src=&quot;https://cdn.plot.ly" in old and "src=&quot;https://cdn.plot.ly" not in shown
    assert len(shown) > 1_000_000 and shown.endswith("<p>text</p>") and html.escape(figure[-300:]) in shown
    assert with_built_in_charts("<p>text</p>") == "<p>text</p>"
