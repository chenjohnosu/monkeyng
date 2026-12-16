#!/usr/bin/env python3
"""Back up and restore monkeyNG's data: reports, chats, accounts, notes and documents.

    python scripts/backup.py create --to DIR [--keep-days 14]
    python scripts/backup.py list --to DIR
    python scripts/backup.py verify FILE
    python scripts/backup.py restore FILE

Only the standard library is used: the same file runs on the host and inside a one-off container,
where the data volumes are mounted ("snapshot" and "unpack" are called by the host side).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any

IMAGE = "monkeyng-open-webui:latest"
PROJECT = "monkeyng"
REPO = Path(__file__).resolve().parent.parent  # "/" inside the container, where it is not used
WEBUI, JOBS, CACHE = Path("/data/webui"), Path("/data/jobs"), Path("/data/cache")
VOLUMES = {"open-webui-data": WEBUI, "monkey-jobs": JOBS, "monkey-cache": CACHE}
# What is saved from each place, in this order. jobs.db must come before webui.db: a report whose note
# is missing from webui.db is deleted by the Notes sync.
PARTS = (("jobs", JOBS), ("webui", WEBUI), ("cache", CACHE))
WEBUI_PARTS = ("webui.db", "uploads", "vector_db")
SKIPPED = ("incoming",)  # half-copied documents of a report being submitted
NAME = re.compile(r"^monkeyng-(\d{8}-\d{6})Z(?:-[a-z0-9-]+)?\.tar\.gz$")


class BackupError(Exception):
    """Something went wrong; the message is for the administrator."""


# --- inside the container ---------------------------------------------------------------------


def _is_sqlite(path: Path) -> bool:
    with path.open("rb") as file:
        return file.read(16) == b"SQLite format 3\x00"


def _copy_database(source: Path, target: Path) -> None:
    """Copy a database that may be in use, and check the copy."""
    with closing(sqlite3.connect(source)) as live, closing(sqlite3.connect(target)) as copy:
        live.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")
        result = copy.execute("PRAGMA integrity_check").fetchone()[0]
    if result != "ok":
        raise BackupError(f"The database {source.name} is damaged: {result}")


def _copy_tree(source: Path, target: Path) -> None:
    """Copy a folder; databases first, then the files they refer to."""
    files = [path for path in sorted(source.rglob("*")) if path.is_file() and not path.is_symlink()]
    files = [path for path in files if not path.name.endswith(("-wal", "-shm", "-journal"))]
    for path in sorted(files, key=lambda path: not path.name.endswith((".db", ".sqlite3"))):
        relative = path.relative_to(source)
        if relative.parts[0] in SKIPPED:
            continue
        copy = target / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        try:
            if _is_sqlite(path):
                _copy_database(path, copy)
            else:
                shutil.copy2(path, copy)
        except FileNotFoundError:  # deleted by its owner while the backup was being made
            continue


def _sha256(stream: IO[bytes]) -> str:
    digest = hashlib.sha256()
    while block := stream.read(1 << 20):
        digest.update(block)
    return digest.hexdigest()


def snapshot(out: IO[bytes], parts: Sequence[tuple[str, Path]] = PARTS) -> None:
    """Write a backup archive of the data folders to out."""
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for part, source in parts:
            if not source.is_dir():
                raise BackupError(f"The data folder {source} is missing.")
            if part == "webui":
                (work / part).mkdir()
                if not (source / "webui.db").is_file():
                    raise BackupError("Open WebUI's database is missing.")
                _copy_database(source / "webui.db", work / part / "webui.db")
                for folder in WEBUI_PARTS[1:]:
                    if (source / folder).is_dir():
                        _copy_tree(source / folder, work / part / folder)
            else:
                (work / part).mkdir()
                _copy_tree(source, work / part)
        files = sorted(path for path in work.rglob("*") if path.is_file())
        sums: dict[str, str] = {}
        for path in files:
            with path.open("rb") as stream:
                sums[path.relative_to(work).as_posix()] = _sha256(stream)
        manifest = {
            "format": 1,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "files": sums,
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        with tarfile.open(fileobj=out, mode="w|gz") as archive:
            archive.add(work / "manifest.json", "manifest.json")
            for path in files:
                archive.add(path, path.relative_to(work).as_posix())


def _empty(folder: Path) -> None:
    for path in folder.iterdir():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def unpack(stream: IO[bytes], parts: Sequence[tuple[str, Path]] = PARTS) -> None:
    """Replace the data folders with the contents of a backup; the services must be stopped."""
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            archive.extractall(work, filter="data")
        manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
        for file, expected in manifest["files"].items():
            with (work / file).open("rb") as saved:
                if _sha256(saved) != expected:
                    raise BackupError(f"{file} in the backup is damaged; nothing was changed.")
        for part, target in parts:
            if part == "webui":  # keeps the downloaded models, which are not in the backup
                for item in (*WEBUI_PARTS, "webui.db-wal", "webui.db-shm"):
                    path = target / item
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink(missing_ok=True)
            else:
                _empty(target)
            if (work / part).is_dir():
                shutil.copytree(work / part, target, dirs_exist_ok=True)


# --- on the host ------------------------------------------------------------------------------


def _container(action: str, image: str, project: str) -> list[str]:
    command = ["docker", "run", "--rm", "-i", "--network", "none"]
    for volume, place in VOLUMES.items():
        command += ["-v", f"{project}_{volume}:{place}"]
    script = f"{Path(__file__).resolve()}:/backup.py:ro"
    return [*command, "-v", script, "--entrypoint", "python", image, "-I", "/backup.py", action]


def verify(file: Path) -> dict[str, Any]:
    """Check every file in a backup against its manifest and return the manifest."""
    try:
        with tarfile.open(file, "r:gz") as archive:
            first = archive.next()
            stream = archive.extractfile(first) if first and first.name == "manifest.json" else None
            if stream is None:
                raise BackupError(f"{file.name} is not a monkeyNG backup.")
            manifest: dict[str, Any] = json.loads(stream.read())
            found: dict[str, str] = {}
            for member in archive:
                content = archive.extractfile(member)
                if member.name != "manifest.json" and content is not None:
                    found[member.name] = _sha256(content)
    except (tarfile.TarError, EOFError, OSError, ValueError) as exc:
        raise BackupError(f"{file.name} cannot be read: {exc}") from exc
    if found != manifest["files"]:
        raise BackupError(f"{file.name} is damaged: its files do not match its list.")
    if not {"webui/webui.db", "jobs/jobs.db"} <= found.keys():
        raise BackupError(f"{file.name} is incomplete: a database is missing.")
    return manifest


def _backups(folder: Path) -> Iterator[tuple[datetime, Path]]:
    """Yield (time, file) for the backups in a folder, newest first."""
    found = [(match.group(1), path) for path in folder.iterdir() if (match := NAME.match(path.name))]
    for stamp, path in sorted(found, reverse=True):
        yield datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=UTC), path


def prune(folder: Path, keep_days: int, now: datetime | None = None) -> list[Path]:
    """Delete backups older than keep_days, but never the newest one; return what was deleted."""
    limit = (now or datetime.now(UTC)) - timedelta(days=keep_days)
    old = [path for made, path in list(_backups(folder))[1:] if made < limit]
    for path in old:
        path.unlink()
    return old


def wait_for_docker(seconds: float) -> None:
    """Give Docker time to start, for a scheduled backup just after the PC was switched on."""
    deadline = time.monotonic() + seconds
    while subprocess.run(["docker", "info"], capture_output=True, check=False).returncode:
        if time.monotonic() >= deadline:
            raise BackupError("Docker is not running.")
        time.sleep(5)


def create(
    folder: Path, *, label: str = "", keep_days: int = 14, image: str = IMAGE, project: str = PROJECT
) -> Path:
    """Make and verify a backup in folder, then delete the expired ones."""
    if label and not re.fullmatch(r"[a-z0-9-]+", label):
        raise BackupError("A label may have only small letters, digits and hyphens.")
    if keep_days < 1:
        raise BackupError("Backups must be kept for at least one day.")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    target = folder / f"monkeyng-{stamp}Z{f'-{label}' if label else ''}.tar.gz"
    partial = target.with_name(f"{target.name}.partial")
    try:
        with partial.open("xb") as out:
            partial.chmod(0o600)
            done = subprocess.run(
                _container("snapshot", image, project), stdout=out, stderr=subprocess.PIPE, check=False
            )
        if done.returncode:
            raise BackupError(f"The backup failed: {done.stderr.decode(errors='replace').strip()[-600:]}")
        verify(partial)
        partial.rename(target)
    finally:
        partial.unlink(missing_ok=True)
    prune(folder, keep_days)
    return target


def _compose(*arguments: str) -> None:
    subprocess.run(["docker", "compose", *arguments], cwd=REPO, check=True)


def restore(file: Path, safety_folder: Path) -> Path:
    """Replace all data with a backup; return the safety backup made just before."""
    verify(file)
    content = file.read_bytes()  # the safety backup may expire this very file
    _compose("stop")
    try:
        safety = create(safety_folder, label="before-restore")
        done = subprocess.run(
            _container("unpack", IMAGE, PROJECT), input=content, stderr=subprocess.PIPE, check=False
        )
        if done.returncode:
            raise BackupError(
                f"The restore failed: {done.stderr.decode(errors='replace').strip()[-600:]}\n"
                f"The data from before is in {safety}."
            )
    finally:
        _compose("start")
    return safety


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Back up and restore monkeyNG's data.")
    actions = parser.add_subparsers(dest="action", required=True)
    make = actions.add_parser("create", help="make a backup and delete expired ones")
    make.add_argument("--to", type=Path, required=True, help="the backup folder")
    make.add_argument("--keep-days", type=int, default=14)
    make.add_argument("--label", default="")
    make.add_argument("--wait-s", type=float, default=0, help="seconds to wait for Docker to start")
    show = actions.add_parser("list", help="list the backups in a folder")
    show.add_argument("--to", type=Path, required=True)
    check = actions.add_parser("verify", help="check that a backup is complete")
    check.add_argument("file", type=Path)
    back = actions.add_parser("restore", help="replace all data with a backup")
    back.add_argument("file", type=Path)
    actions.add_parser("snapshot", help="internal: runs in a container")
    actions.add_parser("unpack", help="internal: runs in a container")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    options = _parser().parse_args(argv)
    try:
        if options.action == "snapshot":
            snapshot(sys.stdout.buffer)
        elif options.action == "unpack":
            unpack(sys.stdin.buffer)
        elif options.action == "create":
            wait_for_docker(options.wait_s)
            made = create(options.to, label=options.label, keep_days=options.keep_days)
            print(f"{datetime.now().isoformat(timespec='seconds')} backed up to {made} "
                  f"({made.stat().st_size / 1e6:.1f} MB)")
        elif options.action == "list":
            for made_at, path in _backups(options.to):
                print(f"{made_at.astimezone():%Y-%m-%d %H:%M}  {path.stat().st_size / 1e6:7.1f} MB  {path.name}")
        elif options.action == "verify":
            manifest = verify(options.file)
            print(f"Good: {len(manifest['files'])} files, made {manifest['created_at']}")
        else:
            manifest = verify(options.file)
            print(f"This replaces ALL current reports, chats, accounts and documents with the state of "
                  f"{manifest['created_at']}. Open WebUI and reports stop for about a minute.")
            if input("Type restore to continue: ").strip() != "restore":
                print("Nothing was changed.")
                return 1
            safety = restore(options.file, options.file.resolve().parent)
            print(f"Restored. The data from before is in {safety}.")
    except (BackupError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
