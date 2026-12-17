"""Administration from the PC: settings decisions, the private job channel, and the command itself."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from aiohttp import ClientSession, UnixConnector

from scripts import admin, inside_openwebui
from webapp.server import Config, create_app


def test_settings_change_only_what_differs_and_then_nothing() -> None:
    other = {"id": "other"}
    fresh = {"ui.enable_signup": True, "ui.banners": [other],
             "user.permissions": {"workspace": {"knowledge": False, "tools": False},
                                  "sharing": {"knowledge": False, "public_knowledge": False}}}
    updates = inside_openwebui.config_updates(fresh)
    assert updates["ui.banners"] == [other, inside_openwebui.BANNER]
    allowed = {f"{group}.{name}" for group, names in updates["user.permissions"].items()
               for name, value in names.items() if value}
    assert allowed == {"workspace.knowledge", "sharing.knowledge", "features.notes"}
    for group, name in inside_openwebui.DENIED:  # Open WebUI treats a missing entry as allowed
        assert updates["user.permissions"][group][name] is False
    assert inside_openwebui.config_updates({**fresh, **updates}) == {}


def test_models_keep_the_administrators_own_choices() -> None:
    own = {"principal_type": "group", "principal_id": "g", "permission": "write", "id": "1"}
    current = {"id": "monkey-analyst", "name": "Mine", "base_model_id": "old", "is_active": False,
               "params": {"num_ctx": 1, "temperature": 0.2}, "access_grants": [own],
               "meta": {"description": "mine", "toolIds": ["other"]}}
    wanted = inside_openwebui.wanted_model(current, "monkey-analyst", "base")
    assert (wanted["name"], wanted["base_model_id"], wanted["is_active"]) == ("Mine", "base", True)
    assert wanted["params"] == {"num_ctx": inside_openwebui.NUM_CTX, "temperature": 0.2}
    assert wanted["meta"] == {"description": "mine", "toolIds": ["other", inside_openwebui.TOOL_ID]}
    assert wanted["access_grants"][1:] == [inside_openwebui.PUBLIC] and len(wanted["access_grants"]) == 2
    assert inside_openwebui.wanted_model(wanted, "monkey-analyst", "base") == wanted


async def test_jobs_are_managed_only_over_the_private_socket(tmp_path: Path) -> None:
    from aiohttp.test_utils import TestClient, TestServer

    from webapp.jobs import JobStore, NewJob

    jobs = tmp_path / "jobs"
    store = JobStore(jobs)
    (tmp_path / "staged").mkdir()
    new = NewJob(owner_id="u", owner_name="Ann", preset="quick", kb_name="Signs", research_question="", topic="",
                 uses_gpu=True, documents=1, characters=1)
    number = store.create(new, tmp_path / "staged").number
    store.close()
    socket = tmp_path / "c.sock"
    app = create_app(Config(jobs_dir=str(jobs), control_socket=str(socket)))
    async with TestClient(TestServer(app)) as browser:
        assert (await browser.get("/jobs")).status == 404
        assert socket.stat().st_mode & 0o077 == 0
        async with ClientSession(connector=UnixConnector(str(socket))) as control:
            listed = await (await control.get("http://c/jobs")).json()
            assert [(job["number"], job["state"]) for job in listed] == [(number, "waiting")]
            assert (await control.post(f"http://c/jobs/{number}/cancel")).status == 204
            assert (await control.post(f"http://c/jobs/{number}/cancel")).status == 409
            assert (await control.delete(f"http://c/jobs/{number}")).status == 204
            assert (await control.delete(f"http://c/jobs/{number}")).status == 404
    assert "command line" in (jobs / "audit.log").read_text()


def test_refuses_without_sudo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(admin.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: pytest.fail("ran a command"))
    assert admin.main(["users"]) == 1


def test_a_password_is_never_on_the_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent: dict[str, Any] = {}

    def run(command: list[str], *, input: str, **_: Any) -> subprocess.CompletedProcess[str]:
        sent.update(command=" ".join(command), request=json.loads(input))
        return subprocess.CompletedProcess(command, 0, stdout="log line\n\n{}\n", stderr="")

    monkeypatch.setattr(admin.os, "geteuid", lambda: 0)
    monkeypatch.setattr(admin.getpass, "getpass", lambda _: "a long password")
    monkeypatch.setattr(subprocess, "run", run)
    assert admin.main(["add-user", "ann@example.com", "Ann"]) == 0
    assert sent["request"] == {"action": "add", "email": "ann@example.com", "name": "Ann", "role": "user",
                               "password": "a long password"}
    assert "a long password" not in sent["command"] + capsys.readouterr().out


def test_deleting_a_job_asks_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(admin.os, "geteuid", lambda: 0)
    monkeypatch.setattr("sys.stdin", io.StringIO("no\n"))
    monkeypatch.setattr(admin, "_jobs", lambda *_: pytest.fail("deleted"))
    assert admin.main(["delete-job", "4"]) == 1


def test_the_backup_folder_comes_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(admin, "REPO", tmp_path)
    with pytest.raises(admin.AdminError, match="MONKEY_BACKUP_DIR"):
        admin._backup_folder(None)
    (tmp_path / ".env").write_text("WEBUI_SECRET_KEY=x\nMONKEY_BACKUP_DIR=/mnt/c/b\n")
    assert admin._backup_folder(None) == Path("/mnt/c/b")


def test_setup_warns_about_outside_services_without_showing_keys() -> None:
    fresh = {"openai.enable": True, "openai.api_keys": [""], "openai.api_base_urls": ["https://api.openai.com/v1"],
             "web.search.enable": False, "audio.stt.engine": "", "tool_server.connections": []}
    assert inside_openwebui.outside_warnings(fresh) == []
    warnings = inside_openwebui.outside_warnings(
        {**fresh, "openai.api_keys": ["sk-secret"], "web.search.enable": True, "audio.stt.engine": "openai"}
    )
    assert len(warnings) == 3 and "secret" not in " ".join(warnings)
