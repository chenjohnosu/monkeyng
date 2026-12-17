"""Archive one Ollama model with the code that used it, so that an analysis can be repeated years later."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["ArchiveError", "archive", "find_models_folder", "verify"]

REPO = Path(__file__).resolve().parent.parent
OLLAMA = "http://localhost:11434"
INFO = "archive.json"
_DIGEST = re.compile(r"sha256[:-]([0-9a-f]{64})")
_README = """This folder holds the language model and the software of a study, archived on {date}.

  Model:        {model}
  Fingerprint:  {digest}
  Ollama:       {ollama}
  monkeyNG:     {code}

Reports name the same fingerprint (under "models") and the same monkeyNG version in their provenance.

To use the model again
  1. Install Ollama {ollama} or later. Quit it.
  2. Set the Windows variable OLLAMA_MODELS to the folder "models" in here, and start Ollama.
     "ollama list" then shows the model, with the start of the fingerprint as its ID.
  3. Unpack {tar} and follow its INSTALL.md. It downloads Open WebUI and other parts from the internet;
     their versions are fixed in Dockerfile and constraints.txt.

To check that no file has changed
  sudo scripts/admin.py check-archive FOLDER

Not in here: your documents and reports (see the backups and the provenance zips), Ollama itself, and the search models.
"""


class ArchiveError(Exception):
    """The archive cannot be made or is damaged; the message is for the administrator."""


def _ask_ollama(path: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{OLLAMA}{path}", timeout=20) as answer:
            found: dict[str, Any] = json.loads(answer.read())
            return found
    except (OSError, ValueError):
        raise ArchiveError("Ollama does not answer. Start it and try again.") from None


def find_models_folder(powershell: str) -> Path:
    """Ask Windows where Ollama keeps its models, and return that folder as seen from WSL."""
    script = (
        "$m=[Environment]::GetEnvironmentVariable('OLLAMA_MODELS','User');"
        "if(-not $m){$m=[Environment]::GetEnvironmentVariable('OLLAMA_MODELS','Machine')};"
        "if(-not $m){$m=\"$env:USERPROFILE\\.ollama\\models\"}; $m"
    )
    try:
        shown = subprocess.run([powershell, "-NoProfile", "-Command", script], capture_output=True, text=True,
                               timeout=30, check=True).stdout.strip()
        folder = Path(subprocess.run(["wslpath", shown], capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        raise ArchiveError("The models folder was not found. Name it with --models.") from None
    return folder


def _files(models: Path, name: str) -> list[Path]:
    """Return every file that belongs to the model: its manifests, and what they refer to."""
    base, _, tag = name.partition(":")
    place = Path(base if "/" in base else f"library/{base}") / (tag or "latest")
    manifests = [p for top in ("manifests", "manifests-v2") for p in sorted((models / top).glob(f"*/{place}")) if p.is_file()]
    if not manifests:
        raise ArchiveError(f"{name} is not in {models}.")
    found = dict.fromkeys(manifests)
    for manifest in manifests:
        for digest in _DIGEST.findall(manifest.read_text(encoding="utf-8")):
            blob = models / "blobs" / f"sha256-{digest}"
            if not blob.is_file():
                raise ArchiveError(f"A file of {name} is missing: {blob.name}")
            found[blob] = None
    return list(found)


def _copy(source: Path, target: Path) -> str:
    """Copy a file and return its checksum."""
    checksum = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, target.open("wb") as writer:
        while block := reader.read(8 << 20):
            checksum.update(block)
            writer.write(block)
    return checksum.hexdigest()


def _checksum(path: Path) -> str:
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def verify(folder: Path) -> dict[str, Any]:
    """Read every file again and compare it with its checksum; return what the archive holds."""
    try:
        info: dict[str, Any] = json.loads((folder / INFO).read_text(encoding="utf-8"))
        files: dict[str, str] = info["files"]
    except (OSError, ValueError, KeyError):
        raise ArchiveError(f"{folder} is not a model archive.") from None
    for name, expected in files.items():
        path = folder / name
        if not path.is_file() or _checksum(path) != expected:
            raise ArchiveError(f"Damaged or missing: {name}. Do not rely on this archive.")
    return info


def archive(name: str, models: Path, to: Path, code: str, say: Callable[[str], None] = print) -> Path:
    """Copy the model and the code into a new folder under `to`, check the copy, and return the folder."""
    digest = next((m["digest"] for m in _ask_ollama("/api/tags").get("models", []) if m.get("name") == name), "")
    if not digest:
        raise ArchiveError(f"Ollama does not have {name}.")
    ollama = str(_ask_ollama("/api/version").get("version", "unknown"))
    files = _files(models, name)
    size = sum(path.stat().st_size for path in files)
    if not to.is_dir():
        raise ArchiveError(f"There is no folder {to}.")
    label = re.sub(r"[^A-Za-z0-9.]+", "-", name)
    folder = to / f"{label}_{digest[:12]}_monkeyng-{code[:7]}"
    if folder.exists():
        verify(folder)
        say("This archive exists already, and it is intact.")
        return folder
    if shutil.disk_usage(to).free < size * 1.05:
        raise ArchiveError(f"Not enough room in {to}: {size / 1e9:.1f} GB needed.")
    say(f"Copying {size / 1e9:.1f} GB. This takes a few minutes.")
    partial = folder.with_name(folder.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        sums: dict[str, str] = {}
        for path in files:
            inside = Path("models") / path.relative_to(models)
            sums[str(inside)] = _copy(path, partial / inside)
            if path.parent.name == "blobs" and path.name != f"sha256-{sums[str(inside)]}":
                raise ArchiveError(f"Ollama's own file is damaged: {path.name}. Run: ollama pull {name}")
        tar = f"monkeyng-{code[:7]}.tar.gz"
        subprocess.run(["git", "-c", f"safe.directory={REPO}", "-C", str(REPO), "archive", "--format=tar.gz",
                        "--prefix=monkeyng/", "-o", str((partial / tar).resolve()), code], check=True, capture_output=True)
        sums[tar] = _checksum(partial / tar)
        date = datetime.now(UTC).strftime("%Y-%m-%d")
        info = {"model": name, "digest": digest, "ollama": ollama, "code": code, "date": date, "files": sums}
        (partial / INFO).write_text(json.dumps(info, indent=2), encoding="utf-8")
        (partial / "README.txt").write_text(
            _README.format(date=date, model=name, digest=digest, ollama=ollama, code=code, tar=tar), encoding="utf-8")
        say("Reading the copy again to check it.")
        verify(partial)
        partial.rename(folder)
    except subprocess.CalledProcessError:
        raise ArchiveError("The code could not be archived.") from None
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return folder
