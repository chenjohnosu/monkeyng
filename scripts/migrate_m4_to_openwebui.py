"""One-way importer: ~/.m4/projects/<name>/ -> Open WebUI Knowledge Base + CogArc cache."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import aiohttp
from pydantic import BaseModel

from monkey_core.cache import DiskStageCache
from monkey_core.models import compute_content_hash


class MigrationSummary(BaseModel):
    """Summary statistics returned after migrating an m4 project to Open WebUI."""

    project_name: str
    kb_id: str
    uploaded_files: int
    seeded_summaries: int


def _load_metadata(proj_path: Path) -> dict[str, Any]:
    """Load the optional ``corpus_metadata.json`` mapping names/doc IDs to entries.

    Returns an empty mapping when the file is absent, unreadable, or not a JSON object.
    """
    meta_path = proj_path / "corpus_metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        data: Any = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _corpus_files(proj_path: Path) -> list[Path]:
    """Return the sorted source files under ``corpus/`` (empty when the dir is absent)."""
    corpus_dir = proj_path / "corpus"
    if not corpus_dir.is_dir():
        return []
    return sorted(p for p in corpus_dir.iterdir() if p.is_file())


def _resolve_text(proj_path: Path, key: str, entry: Any) -> str | None:
    """Find UTF-8 text for a document in ``text_cache/`` or ``corpus/``.

    Tries the metadata key and any ``file_name`` the entry carries. Returns ``None`` when no
    candidate is present or every candidate is binary (undecodable as UTF-8).
    """
    names: list[str] = [key]
    if isinstance(entry, dict):
        file_name = entry.get("file_name")
        if isinstance(file_name, str):
            names.append(file_name)
    for name in names:
        for sub in ("text_cache", "corpus"):
            candidate = proj_path / sub / name
            if not candidate.is_file():
                continue
            try:
                return candidate.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    return None


def _summary_for(entry: Any) -> str | None:
    """Return a non-empty ``holistic_summary`` from a metadata entry, if present."""
    if isinstance(entry, str) and entry.strip():
        return entry
    if isinstance(entry, dict):
        summary = entry.get("holistic_summary")
        if isinstance(summary, str) and summary.strip():
            return summary
    return None


def _fallback_hash(entry: Any) -> str:
    """Return the entry's ``content_hash`` string when available, else the empty string."""
    if isinstance(entry, dict):
        fallback = entry.get("content_hash", "")
        if isinstance(fallback, str):
            return fallback
    return ""


async def migrate_m4_project(
    *,
    project_dir: str | Path,
    kb_name: str,
    webui_url: str,
    api_key: str,
    cache_dir: str | Path,
    synthesis_model: str = "gemma4:31b-it-qat",
) -> MigrationSummary:
    """Upload m4 corpus files into an Open WebUI Knowledge Base and seed holistic_summary DiskStageCache."""
    proj_path = Path(project_dir)
    if not proj_path.is_dir():
        raise FileNotFoundError(f"m4 project directory not found: {proj_path}")

    metadata = _load_metadata(proj_path)
    base = webui_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}

    uploaded_files = 0
    kb_id = ""
    async with aiohttp.ClientSession(headers=headers) as session:
        async with session.post(
            f"{base}/api/v1/knowledge/create",
            json={
                "name": kb_name,
                "description": f"Migrated from m4 project {proj_path.name}",
            },
        ) as resp:
            resp.raise_for_status()
            create_json: Any = await resp.json()
            kb_id = str(create_json["id"])

        for path in _corpus_files(proj_path):
            data = aiohttp.FormData()
            data.add_field("file", path.read_bytes(), filename=path.name)
            async with session.post(f"{base}/api/v1/files/", data=data) as file_resp:
                file_resp.raise_for_status()
                file_json: Any = await file_resp.json()
                file_id = str(file_json["id"])
                async with session.post(
                    f"{base}/api/v1/knowledge/{kb_id}/file/add",
                    json={"file_id": file_id},
                ) as add_resp:
                    add_resp.raise_for_status()
            uploaded_files += 1

    cache = DiskStageCache(cache_dir)
    seeded_summaries = 0
    for key, entry in metadata.items():
        summary = _summary_for(entry)
        if summary is None:
            continue
        text = _resolve_text(proj_path, key, entry)
        content_hash = compute_content_hash(text) if text is not None else _fallback_hash(entry)
        cache.set(content_hash, "synthesis", synthesis_model, {"holistic_summary": summary})
        seeded_summaries += 1

    return MigrationSummary(
        project_name=proj_path.name,
        kb_id=kb_id,
        uploaded_files=uploaded_files,
        seeded_summaries=seeded_summaries,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the m4 -> Open WebUI importer."""
    parser = argparse.ArgumentParser(
        description="Import an m4 project corpus into an Open WebUI Knowledge Base and seed its cache.",
    )
    parser.add_argument("--m4-project", required=True, help="m4 project name (under --m4-root).")
    parser.add_argument(
        "--m4-root",
        default=Path.home() / ".m4" / "projects",
        help="Root directory containing m4 projects.",
    )
    parser.add_argument("--kb-name", required=True, help="Name of the Open WebUI Knowledge Base.")
    parser.add_argument("--webui-url", required=True, help="Base URL of the Open WebUI instance.")
    parser.add_argument("--api-key", required=True, help="Open WebUI personal API key.")
    parser.add_argument("--cache-dir", required=True, help="Directory for the DiskStageCache to seed.")
    parser.add_argument(
        "--synthesis-model",
        default="gemma4:31b-it-qat",
        help="Model id used as the synthesis stage key (default: gemma4:31b-it-qat).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI args, run the migration, print the JSON summary, and return 0."""
    args = build_arg_parser().parse_args(argv)
    project_dir = Path(args.m4_root) / args.m4_project
    summary = asyncio.run(
        migrate_m4_project(
            project_dir=project_dir,
            kb_name=args.kb_name,
            webui_url=args.webui_url,
            api_key=args.api_key,
            cache_dir=args.cache_dir,
            synthesis_model=args.synthesis_model,
        )
    )
    print(json.dumps(summary.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
