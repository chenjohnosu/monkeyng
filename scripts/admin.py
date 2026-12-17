#!/usr/bin/env python3
"""Administer monkeyNG on this PC: sudo scripts/admin.py COMMAND

    https                         show the HTTPS certificate and how long it is valid
    https-request NAME            make a key and a request for the certificate authority
    https-install FILE            install the certificate the authority sent
    setup [--check]               settings, chat tool and model of Open WebUI
    users                         list the accounts
    add-user EMAIL "NAME"         create an account (--admin for an administrator)
    password EMAIL                give an account a new password
    role EMAIL user|admin|pending change what an account may do; pending blocks it
    jobs                          list all reports and jobs
    cancel-job NUMBER             stop a waiting or running job
    check-report NUMBER           check a finished report; prints only counts that are safe to share
    delete-job NUMBER             delete a job, its report and its files for good
    backup | backups              make a backup now | list the backups
    restore FILE                  replace all data with a backup
    archive-model --to FOLDER     keep the model and the live code for a study, and check the copy
    check-archive FOLDER          check that an archive is still intact
    update | rollback             install the code in this folder | go back to the version before

The backup folder is MONKEY_BACKUP_DIR in .env, or --to.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import secrets
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__:
    from scripts import backup, certificates, model_archive, update
else:
    import backup  # type: ignore[import-not-found, no-redef]
    import certificates  # type: ignore[import-not-found, no-redef]
    import model_archive  # type: ignore[import-not-found, no-redef]
    import update  # type: ignore[import-not-found, no-redef]

REPO = Path(__file__).resolve().parent.parent
MODEL = "gemma4:31b-it-qat"
SOCKET = "/run/monkey-control.sock"
OLLAMA_LIMITS = {"LLAMA_ARG_CTX_CHECKPOINTS": "3", "LLAMA_ARG_CACHE_RAM": "1024"}


class AdminError(Exception):
    """The command cannot be carried out; the message is for the administrator."""


def _openwebui(action: str, **values: Any) -> dict[str, Any]:
    """Run one action inside monkey-webui; values go over standard input, not the command line."""
    command = ["docker", "exec", "-i", "-w", "/app/backend", "-e", "PYTHONPATH=/app/backend", "monkey-webui",
               "python", "/app/monkeyNG/scripts/inside_openwebui.py"]
    done = subprocess.run(
        command, input=json.dumps({"action": action, **values}), capture_output=True, text=True, check=False
    )
    lines = done.stdout.strip().splitlines()
    try:
        answer: dict[str, Any] = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise AdminError(f"Open WebUI did not answer: {done.stderr.strip()[-600:]}") from None
    if "error" in answer:
        raise AdminError(answer["error"])
    return answer


def _jobs(method: str, path: str) -> str:
    """Ask the report service over its private socket."""
    done = subprocess.run(
        ["docker", "exec", "monkey-reports", "curl", "-sS", "-w", "\n%{http_code}", "--unix-socket", SOCKET,
         "-X", method, f"http://control{path}"],
        capture_output=True, text=True, check=False,
    )
    if done.returncode:
        raise AdminError(f"The report service did not answer: {done.stderr.strip()[-300:]}")
    text, _, code = done.stdout.rpartition("\n")
    if not code.startswith("2"):
        raise AdminError(text or f"The report service answered {code}.")
    return text


def _check_report(number: int) -> int:
    """Check a report inside the report service. Its error output may quote documents, so it is not shown."""
    print("Checking with the local model. This can take several minutes, and chat may wait.", flush=True)
    done = subprocess.run(
        ["docker", "exec", "monkey-reports", "python", "-m", "webapp.report_check", str(number)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False,
    )
    print(done.stdout.strip() or "The check did not start. Is monkey-reports running?")
    if not done.returncode:
        print("\nThe lines above hold no document text and are safe to share. If the report has provenance, its private "
              "review is on the Reports page: Open review.")
    return done.returncode


def _powershell() -> str:
    """Return the path of PowerShell as seen from WSL."""
    return shutil.which("powershell.exe") or "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"


def _archive_model(options: argparse.Namespace) -> None:
    """Archive the model with the code that is running now."""
    code = update.live_version()
    if code == "unknown" or code.endswith("-modified"):
        raise AdminError("The running version is not a saved one. Commit the code, run update, and try again.")
    models = options.models or model_archive.find_models_folder(_powershell())
    folder = model_archive.archive(options.model, models, options.to, code)
    print(f"Archived and checked: {folder}\nREADME.txt in it says how to use it again.")


def ollama_limit_warnings() -> list[str]:
    """Report missing Ollama memory limits on a Windows PC; without them PC memory fills up."""
    shell = _powershell()
    if not Path(shell).is_file():
        return []
    names = ",".join(f"'{name}'" for name in OLLAMA_LIMITS)
    script = f"{names} | ForEach-Object {{ \"$_=$([Environment]::GetEnvironmentVariable($_,'User'))\" }}"
    try:
        done = subprocess.run(
            [shell, "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return ["The Ollama memory limits could not be read; see INSTALL.md."]
    found = dict(line.strip().split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    return [
        f"Windows variable {name} is {found.get(name) or 'not set'}, expected {value}; see INSTALL.md."
        for name, value in OLLAMA_LIMITS.items()
        if found.get(name) != value
    ]


def setup(model: str, *, check: bool) -> None:
    """Show or change what differs, and restart Open WebUI when it has to reload something."""
    answer = _openwebui("setup", apply=False, model=model)
    if answer["changes"] and not check:
        if answer["restart"]:
            update.check_quiet()
        answer = _openwebui("setup", apply=True, model=model)
        if answer["restart"]:
            subprocess.run(["docker", "restart", "monkey-webui"], check=True, capture_output=True)
            update.wait_healthy()
        left = _openwebui("setup", apply=False, model=model)["changes"]
        if left:
            raise AdminError(f"These settings did not take: {'; '.join(left)}")
    for change in answer["changes"]:
        print(f"{'Differs' if check else 'Changed'}: {change}")
    for warning in [*answer["warnings"], *certificate_warnings(), *ollama_limit_warnings()]:
        print(f"Warning: {warning}")
    if not answer["changes"]:
        print("Everything is already set.")


def certificate_warnings() -> list[str]:
    """Warn in good time before the certificate ends."""
    try:
        text, days = certificates.status()
    except certificates.CertificateError as exc:
        return [str(exc)]
    return [f"The HTTPS certificate ends in {days} days ({text})."] if days < 30 else []


def _https(options: argparse.Namespace) -> None:
    """Show, request or install the certificate."""
    if options.command == "https-request":
        request = certificates.create_request(options.names, options.subject)
        print(f"Send this file to your certificate authority: {request}\nThe private key stays in certs/; never send it.")
    elif options.command == "https-install":
        certificates.install(options.file)
        subprocess.run(["docker", "restart", "monkey-https"], check=True, capture_output=True)
        update.wait_healthy()
    print(f"Certificate: {certificates.status()[0]}.")


def _new_password() -> str:
    """Ask for a password twice; make one up when nothing is typed."""
    first = getpass.getpass("New password (Enter to make one up): ")
    if not first:
        made = secrets.token_urlsafe(12)
        print(f"Temporary password: {made}")
        return made
    if getpass.getpass("Again: ") != first:
        raise AdminError("The two passwords differ. Nothing was changed.")
    return first


def _when(seconds: int | None) -> str:
    return f"{datetime.fromtimestamp(seconds):%Y-%m-%d %H:%M}" if seconds else "never"


def _backup_folder(given: Path | None) -> Path:
    """Return the folder from the command line or from .env."""
    if given:
        return given
    env = REPO / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.is_file() else []:
        name, _, value = line.partition("=")
        if name.strip() == "MONKEY_BACKUP_DIR" and value.strip():
            return Path(value.strip())
    raise AdminError("No backup folder: add MONKEY_BACKUP_DIR=... to .env, or use --to.")


def _confirm(question: str, word: str) -> None:
    if input(f"{question} Type {word} to continue: ").strip() != word:
        raise AdminError("Nothing was changed.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    item = commands.add_parser("setup")
    item.add_argument("--check", action="store_true")
    item.add_argument("--model", default=MODEL)
    item = commands.add_parser("https-request")
    item.add_argument("names", nargs="+", metavar="NAME", help="full name of this PC, e.g. pc1.example.edu")
    item.add_argument("--subject", default="", help="e.g. '/C=US/ST=Oregon/O=Example University'")
    commands.add_parser("https-install").add_argument("file", type=Path)
    item = commands.add_parser("add-user")
    item.add_argument("email")
    item.add_argument("name")
    item.add_argument("--admin", action="store_true")
    commands.add_parser("password").add_argument("email")
    item = commands.add_parser("role")
    item.add_argument("email")
    item.add_argument("role", choices=("user", "admin", "pending"))
    for name in ("cancel-job", "delete-job", "check-report"):
        commands.add_parser(name).add_argument("number", type=int)
    for name in ("backup", "backups", "update"):
        commands.add_parser(name).add_argument("--to", type=Path)
    commands.add_parser("restore").add_argument("file", type=Path)
    item = commands.add_parser("archive-model")
    item.add_argument("--to", type=Path, required=True, help="for example an external drive: /mnt/e/archive")
    item.add_argument("--model", default=MODEL)
    item.add_argument("--models", type=Path, help="Ollama's models folder, if it is not found by itself")
    commands.add_parser("check-archive").add_argument("folder", type=Path)
    for name in ("https", "users", "jobs", "rollback"):
        commands.add_parser(name)
    return parser


def _run(options: argparse.Namespace) -> int:
    """Carry out one command; return the exit code."""
    command = options.command
    if command == "setup":
        setup(options.model, check=options.check)
    elif command.startswith("https"):
        _https(options)
    elif command == "users":
        for user in _openwebui("users")["users"]:
            print(f"{user['role']:8} {user['email']:36} {user['name']:24} last seen {_when(user['last_active_at'])}")
    elif command == "add-user":
        role = "admin" if options.admin else "user"
        _openwebui("add", email=options.email, name=options.name, role=role, password=_new_password())
        print(f"Added {options.email}.")
    elif command == "password":
        _openwebui("password", email=options.email, password=_new_password())
        print(f"Changed. {options.email} has to sign in again.")
    elif command == "role":
        _openwebui("role", email=options.email, role=options.role)
        print(f"{options.email} is now {options.role}.")
    elif command == "jobs":
        for job in json.loads(_jobs("GET", "/jobs")):
            print(f"{job['number']:5} {job['state']:10} {job['preset']:14} {job['owner_name']:20} "
                  f"{job['kb_name']:24} {job['submitted_at'][:16]} {job['disk_bytes'] / 1e6:6.1f} MB")
    elif command == "cancel-job":
        _jobs("POST", f"/jobs/{options.number}/cancel")
        print("Cancelled.")
    elif command == "check-report":
        return _check_report(options.number)
    elif command == "delete-job":
        _confirm(f"This deletes job {options.number} with its report and files for good.", "delete")
        _jobs("DELETE", f"/jobs/{options.number}")
        print("Deleted.")
    elif command == "backup":
        return backup.main(["create", "--to", str(_backup_folder(options.to))])
    elif command == "backups":
        return backup.main(["list", "--to", str(_backup_folder(options.to))])
    elif command == "restore":
        file = options.file if options.file.exists() else _backup_folder(None) / options.file
        return backup.main(["restore", str(file)])
    elif command == "archive-model":
        _archive_model(options)
    elif command == "check-archive":
        info = model_archive.verify(options.folder)
        print(f"Intact: {info['model']} ({info['digest'][:12]}) and monkeyNG {info['code'][:7]}, archived on {info['date']}.")
    elif command == "update":
        return update.main(["--backup-to", str(_backup_folder(options.to))])
    else:
        return update.main(["--rollback"])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command as root; return the exit code."""
    options = _parser().parse_args(argv)
    if os.geteuid() != 0:
        print("Please run this with sudo.", file=sys.stderr)
        return 1
    try:
        return _run(options)
    except (AdminError, update.UpdateError, certificates.CertificateError, model_archive.ArchiveError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
