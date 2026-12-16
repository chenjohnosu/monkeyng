"""Backups: complete, verified, expired safely, and restorable."""

from __future__ import annotations

import io
import sqlite3
import subprocess
import tarfile
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scripts import backup


def _database(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS t (v TEXT)")
        db.execute("DELETE FROM t")
        db.execute("INSERT INTO t VALUES (?)", (value,))
        db.commit()


def _value(path: Path) -> str:
    with closing(sqlite3.connect(path)) as db:
        return str(db.execute("SELECT v FROM t").fetchone()[0])


@pytest.fixture
def parts(tmp_path: Path) -> tuple[tuple[str, Path], ...]:
    """Data folders like the live ones."""
    data = tmp_path / "data"
    _database(data / "jobs/jobs.db", "jobs")
    (data / "jobs/J0001/output").mkdir(parents=True)
    (data / "jobs/J0001/output/report.html").write_text("report")
    (data / "jobs/incoming").mkdir()
    (data / "jobs/incoming/half.txt").write_text("half")
    _database(data / "webui/webui.db", "webui")
    (data / "webui/webui.db.bak-old").write_text("old")
    (data / "webui/uploads").mkdir()
    (data / "webui/uploads/a.docx").write_text("interview")
    _database(data / "webui/vector_db/chroma.sqlite3", "index")
    (data / "webui/cache").mkdir()
    (data / "webui/cache/model.bin").write_text("model")
    (data / "cache").mkdir()
    (data / "cache/summary.json").write_text("{}")
    return (("jobs", data / "jobs"), ("webui", data / "webui"), ("cache", data / "cache"))


def _save(parts: tuple[tuple[str, Path], ...], path: Path) -> Path:
    with path.open("wb") as out:
        backup.snapshot(out, parts)
    return path


def test_holds_the_records_but_not_models_or_old_copies(
    parts: tuple[tuple[str, Path], ...], tmp_path: Path
) -> None:
    files = backup.verify(_save(parts, tmp_path / "b.tar.gz"))["files"]
    assert set(files) == {
        "jobs/jobs.db", "jobs/J0001/output/report.html", "webui/webui.db", "webui/uploads/a.docx",
        "webui/vector_db/chroma.sqlite3", "cache/summary.json",
    }


def test_includes_writes_not_yet_folded_into_the_database(
    parts: tuple[tuple[str, Path], ...], tmp_path: Path
) -> None:
    with closing(sqlite3.connect(parts[0][1] / "jobs.db")) as live:
        live.execute("UPDATE t SET v = 'newest'")
        live.commit()
        file = _save(parts, tmp_path / "b.tar.gz")
    with tarfile.open(file) as archive:
        archive.extractall(tmp_path / "x", filter="data")
    assert _value(tmp_path / "x/jobs/jobs.db") == "newest"


def test_restore_brings_back_the_old_state_and_keeps_models(
    parts: tuple[tuple[str, Path], ...], tmp_path: Path
) -> None:
    file = _save(parts, tmp_path / "b.tar.gz")
    jobs, webui = parts[0][1], parts[1][1]
    _database(jobs / "jobs.db", "changed")
    _database(webui / "webui.db", "changed")
    (jobs / "J0002").mkdir()
    (webui / "uploads/a.docx").unlink()
    (webui / "uploads/new.docx").write_text("new")
    with file.open("rb") as stream:
        backup.unpack(stream, parts)
    assert (_value(jobs / "jobs.db"), _value(webui / "webui.db")) == ("jobs", "webui")
    assert not (jobs / "J0002").exists()
    assert [path.name for path in (webui / "uploads").iterdir()] == ["a.docx"]
    assert (webui / "cache/model.bin").read_text() == "model"


def _tampered(file: Path, target: Path) -> Path:
    with tarfile.open(file) as old, tarfile.open(target, "w:gz") as new:
        for member in old:
            content = old.extractfile(member)
            assert content is not None
            data = content.read()
            if member.name.endswith("a.docx"):
                data = b"X" * len(data)
            new.addfile(member, io.BytesIO(data))
    return target


def test_a_damaged_backup_is_refused_before_anything_changes(
    parts: tuple[tuple[str, Path], ...], tmp_path: Path
) -> None:
    file = _save(parts, tmp_path / "b.tar.gz")
    bad = _tampered(file, tmp_path / "bad.tar.gz")
    with pytest.raises(backup.BackupError, match="damaged"):
        backup.verify(bad)
    _database(parts[0][1] / "jobs.db", "current")
    with bad.open("rb") as stream, pytest.raises(backup.BackupError, match="nothing was changed"):
        backup.unpack(stream, parts)
    assert _value(parts[0][1] / "jobs.db") == "current"
    cut = tmp_path / "cut.tar.gz"
    cut.write_bytes(file.read_bytes()[:-200])
    with pytest.raises(backup.BackupError):
        backup.verify(cut)


def test_expiry_touches_only_our_old_files_and_never_the_newest(tmp_path: Path) -> None:
    now = datetime(2027, 1, 31, tzinfo=UTC)
    names = [f"monkeyng-{now - timedelta(days=days):%Y%m%d-%H%M%S}Z.tar.gz" for days in (1, 13, 15, 40)]
    for name in [*names, "thesis.tar.gz"]:
        (tmp_path / name).touch()
    assert {path.name for path in backup.prune(tmp_path, 14, now)} == set(names[2:])
    assert (tmp_path / "thesis.tar.gz").exists()
    assert backup.prune(tmp_path, 14, now + timedelta(days=365)) == [tmp_path / names[1]]
    assert (tmp_path / names[0]).exists()


def test_a_failed_backup_leaves_nothing_and_deletes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = [tmp_path / f"monkeyng-2020010{day}-000000Z.tar.gz" for day in (1, 2)]
    for path in old:
        path.touch()

    def fail(*_: Any, **__: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess([], 1, stderr=b"no docker")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(backup.BackupError, match="no docker"):
        backup.create(tmp_path)
    assert sorted(tmp_path.iterdir()) == old


def test_create_makes_a_verified_private_file(
    parts: tuple[tuple[str, Path], ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(command: list[str], *, stdout: Any, **_: Any) -> subprocess.CompletedProcess[bytes]:
        assert command[-1] == "snapshot" and "none" in command
        backup.snapshot(stdout, parts)
        return subprocess.CompletedProcess(command, 0, stderr=b"")

    monkeypatch.setattr(subprocess, "run", run)
    made = backup.create(tmp_path / "to", label="before-update")
    assert backup.NAME.match(made.name) and made.stat().st_mode & 0o077 == 0
    assert list((tmp_path / "to").iterdir()) == [made]
    with pytest.raises(backup.BackupError, match="label"):
        backup.create(tmp_path / "to", label="../x")
