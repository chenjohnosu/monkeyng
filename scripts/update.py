#!/usr/bin/env python3
"""Update the live monkeyNG services to the code in this folder, with a backup and a way back.

    python scripts/update.py --backup-to DIR
    python scripts/update.py --rollback

Also does the first start on a new PC, where there is nothing to back up yet.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

if __package__:
    from scripts import backup, certificates
else:
    import backup  # type: ignore[import-not-found, no-redef]
    import certificates  # type: ignore[import-not-found, no-redef]

REPO = Path(__file__).resolve().parent.parent
IMAGE, PREVIOUS = "monkeyng-open-webui:latest", "monkeyng-open-webui:previous"
SERVICES = ("monkey-gateway", "monkey-webui", "monkey-reports", "monkey-https")
HEALTH_WAIT_S = 300.0

_ACTIVE_JOBS = (
    "import sqlite3; print(sqlite3.connect('file:/app/backend/data/monkey_jobs/jobs.db?mode=ro', uri=True)"
    ".execute(\"SELECT count(*) FROM jobs WHERE state IN ('waiting', 'running')\").fetchone()[0])"
)
# Prints the names of the installed chat tool and filter that differ from the code in the image.
_STALE_CODE = """
import pathlib, sqlite3
db = sqlite3.connect('file:/app/backend/data/webui.db?mode=ro', uri=True)
for table, item, file in (('tool', 'monkey_corpus_suite', 'monkey_tool.py'),
                          ('function', 'monkey_queue', 'queue_filter.py')):
    row = db.execute(f'SELECT content FROM {table} WHERE id = ?', (item,)).fetchone()
    wanted = pathlib.Path('/app/monkeyNG/openwebui', file).read_text(encoding='utf-8')
    if row is None or row[0] != wanted:
        print(file)
"""


class UpdateError(Exception):
    """The update cannot go on; the message is for the administrator."""


def _output(*command: str) -> str:
    """Return a command's output, or raise with what it said."""
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=False)
    if done.returncode:
        raise UpdateError(f"{' '.join(command[:3])} failed: {done.stderr.strip()[-600:]}")
    return done.stdout.strip()


def _exists(kind: str, name: str) -> bool:
    command = ["docker", kind, "inspect", name]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


def _running() -> set[str]:
    return set(_output("docker", "ps", "--format", "{{.Names}}").splitlines()) & set(SERVICES)


def code_version() -> str:
    """Return the git commit of this folder, marked when there are uncommitted changes."""
    git = ("git", "-c", f"safe.directory={REPO}")  # also when run by root
    commit = _output(*git, "rev-parse", "HEAD")
    return f"{commit}-modified" if _output(*git, "status", "--porcelain") else commit


def live_version() -> str:
    """Return the git commit that the report service is running."""
    values = json.loads(_output("docker", "inspect", "--format", "{{json .Config.Env}}", "monkey-reports"))
    return next((v.partition("=")[2] for v in values if v.startswith("MONKEY_CODE_VERSION=")), "unknown")


def check_quiet() -> None:
    """Refuse to go on while someone would lose work."""
    running = _running()
    if "monkey-reports" in running:
        count = int(_output("docker", "exec", "monkey-reports", "python", "-c", _ACTIVE_JOBS))
        if count:
            raise UpdateError(f"{count} report(s) waiting or running. Try again when they are finished.")
    if "monkey-gateway" in running:
        status = json.loads(
            _output("docker", "exec", "monkey-gateway", "curl", "-fsS", "http://localhost:11434/gateway/status")
        )
        if status["job"] or status["chat_active"] or status["chat_waiting"]:
            raise UpdateError("Someone is using the model now. Try again in a few minutes.")


def wait_healthy() -> None:
    """Wait until all services answer."""
    deadline = time.monotonic() + HEALTH_WAIT_S
    waiting = list(SERVICES)
    while waiting:
        waiting = [
            name for name in waiting
            if _output("docker", "inspect", "-f", "{{.State.Health.Status}}", name) != "healthy"
        ]
        if waiting and time.monotonic() > deadline:
            raise UpdateError(
                f"Not healthy after {HEALTH_WAIT_S:.0f} s: {', '.join(waiting)}. "
                "To go back: sudo scripts/admin.py rollback"
            )
        if waiting:
            time.sleep(3)


def update(backup_folder: Path) -> None:
    """Back up, build, restart and check."""
    version = code_version()
    certificate, _ = certificates.status()  # without one the pages would not open
    check_quiet()
    if _exists("image", IMAGE) and _exists("volume", f"{backup.PROJECT}_open-webui-data"):
        print(f"Backed up to {backup.create(backup_folder, label='before-update')}")
    if _exists("image", IMAGE):
        _output("docker", "tag", IMAGE, PREVIOUS)
    print("Building; the services keep running...")
    subprocess.run(
        ["docker", "compose", "build"], cwd=REPO, check=True, env={**os.environ, "MONKEY_CODE_VERSION": version}
    )
    check_quiet()  # a report may have started during the build
    subprocess.run(["docker", "compose", "up", "-d", "--no-build"], cwd=REPO, check=True)
    wait_healthy()
    print(f"Running version {version}.\nCertificate: {certificate}.")
    if stale := _output("docker", "exec", "monkey-webui", "python", "-c", _STALE_CODE).split():
        print(f"Now run sudo scripts/admin.py setup: {' and '.join(stale)} must be installed in Open WebUI.")


def rollback() -> None:
    """Go back to the image from before the last update; the data is left alone."""
    if not _exists("image", PREVIOUS):
        raise UpdateError("There is no previous version on this PC.")
    check_quiet()
    _output("docker", "tag", PREVIOUS, IMAGE)
    subprocess.run(["docker", "compose", "up", "-d", "--no-build"], cwd=REPO, check=True)
    wait_healthy()
    print("The previous version is running again.")


def main(argv: Sequence[str] | None = None) -> int:
    """Run an update or a rollback; return the exit code."""
    parser = argparse.ArgumentParser(description="Update the live monkeyNG services.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--backup-to", type=Path, help="the backup folder")
    action.add_argument("--rollback", action="store_true", help="go back to the version before the last update")
    options = parser.parse_args(argv)
    try:
        if options.rollback:
            rollback()
        else:
            update(options.backup_to)
    except (UpdateError, backup.BackupError, certificates.CertificateError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
