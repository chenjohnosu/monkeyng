"""Updating: refuses when busy, backs up first, and can go back."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import backup, certificates, update


class Docker:
    """Stands in for docker and git; records the commands."""

    def __init__(self, *, jobs: int = 0, chats: int = 0, build_fails: bool = False, stale: str = "") -> None:
        self.jobs, self.chats, self.build_fails, self.stale = jobs, chats, build_fails, stale
        self.commands: list[str] = []
        self.version = ""

    def __call__(self, command: list[str] | tuple[str, ...], **options: Any) -> subprocess.CompletedProcess[str]:
        text = " ".join(command)
        self.commands.append(text)
        out = ""
        if "rev-parse" in text:
            out = "abc123"
        elif text.startswith("docker ps"):
            out = "\n".join(update.SERVICES)
        elif "gateway/status" in text:
            out = f'{{"job": null, "chat_active": {self.chats}, "chat_waiting": 0}}'
        elif update._ACTIVE_JOBS in text:
            out = str(self.jobs)
        elif "State.Health.Status" in text:
            out = "healthy"
        elif update._STALE_CODE in text:
            out = self.stale
        elif text == "docker compose build":
            self.version = options["env"]["MONKEY_CODE_VERSION"]
            if self.build_fails:
                raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, stdout=out, stderr="")

    def ran(self, start: str) -> bool:
        return any(command.startswith(start) for command in self.commands)


def _use(monkeypatch: pytest.MonkeyPatch, docker: Docker) -> Docker:
    monkeypatch.setattr(subprocess, "run", docker)

    def create(folder: Path, **_: Any) -> Path:
        docker.commands.append("BACKUP")
        return folder / "b.tar.gz"

    monkeypatch.setattr(backup, "create", create)
    monkeypatch.setattr(certificates, "status", lambda: ("test certificate", 90))
    return docker


def test_backs_up_and_keeps_the_old_image_before_building(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docker = _use(monkeypatch, Docker(stale="monkey_tool.py"))
    assert update.main(["--backup-to", str(tmp_path)]) == 0
    steps = ["BACKUP", f"docker tag {update.IMAGE} {update.PREVIOUS}", "docker compose build",
             "docker compose up -d --no-build"]
    assert [command for command in docker.commands if command in steps] == steps
    assert docker.version == "abc123"
    assert "monkey_tool.py must be installed" in capsys.readouterr().out


@pytest.mark.parametrize("docker", [Docker(jobs=1), Docker(chats=1)])
def test_refuses_while_the_system_is_in_use(
    docker: Docker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use(monkeypatch, docker)
    assert update.main(["--backup-to", str(tmp_path)]) == 1
    assert "BACKUP" not in docker.commands and not docker.ran("docker compose")


def test_a_failed_build_does_not_restart_anything(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    docker = _use(monkeypatch, Docker(build_fails=True))
    assert update.main(["--backup-to", str(tmp_path)]) == 1
    assert not docker.ran("docker compose up")


def test_rollback_uses_the_previous_image_without_building(monkeypatch: pytest.MonkeyPatch) -> None:
    docker = _use(monkeypatch, Docker())
    assert update.main(["--rollback"]) == 0
    assert docker.ran(f"docker tag {update.PREVIOUS} {update.IMAGE}")
    assert docker.ran("docker compose up") and not docker.ran("docker compose build")


def test_needs_a_certificate_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    docker = _use(monkeypatch, Docker())

    def missing() -> tuple[str, int]:
        raise certificates.CertificateError("There is no certificate yet.")

    monkeypatch.setattr(certificates, "status", missing)
    assert update.main(["--backup-to", str(tmp_path)]) == 1
    assert "BACKUP" not in docker.commands and not docker.ran("docker compose")
