"""The archive of a model: complete, checked, and never left half done."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import model_archive
from scripts.model_archive import ArchiveError, archive, verify

NAME = "gemma4:31b"
CODE = "a" * 40


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A models folder with two models that share nothing, and an Ollama that lists one of them."""
    root = tmp_path / "models"
    (root / "blobs").mkdir(parents=True)
    for name, text in (("gemma4/31b", "weights"), ("other/latest", "other weights")):
        digest = hashlib.sha256(text.encode()).hexdigest()
        (root / "blobs" / f"sha256-{digest}").write_text(text)
        manifest = root / "manifests" / "registry.ollama.ai" / "library" / name
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"layers": [{"digest": f"sha256:{digest}"}]}))
    answers: dict[str, Any] = {"/api/tags": {"models": [{"name": NAME, "digest": "d" * 64}]}, "/api/version": {"version": "1.2"}}
    monkeypatch.setattr(model_archive, "_ask_ollama", lambda path: answers[path])

    def git(command: list[str], **_: Any) -> None:
        Path(command[command.index("-o") + 1]).write_text("code")

    monkeypatch.setattr(model_archive.subprocess, "run", git)
    (tmp_path / "to").mkdir()
    return root


def _archive(models: Path) -> Path:
    return archive(NAME, models, models.parent / "to", CODE, say=lambda _: None)


def test_holds_only_this_model_and_can_be_checked(models: Path) -> None:
    folder = _archive(models)
    assert [p.read_text() for p in (folder / "models" / "blobs").iterdir()] == ["weights"]
    info = verify(folder)
    assert (info["model"], info["ollama"], info["code"]) == (NAME, "1.2", CODE)
    assert "d" * 64 in (folder / "README.txt").read_text()
    assert _archive(models) == folder, "a second time changes nothing"


def test_a_changed_file_is_noticed(models: Path) -> None:
    folder = _archive(models)
    next((folder / "models" / "blobs").iterdir()).write_text("w3ights")
    with pytest.raises(ArchiveError, match="Damaged"):
        verify(folder)


def test_a_damaged_original_leaves_nothing_behind(models: Path) -> None:
    for blob in (models / "blobs").iterdir():
        blob.write_text("damaged")
    with pytest.raises(ArchiveError, match="ollama pull"):
        _archive(models)
    assert list((models.parent / "to").iterdir()) == []


def test_unknown_models_are_refused(models: Path) -> None:
    with pytest.raises(ArchiveError, match="does not have"):
        archive("nope:1b", models, models.parent / "to", CODE)
