"""Build the provenance record of a finished report and write its JSON, zip and report files."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from monkey_core.models import ParsedDocument
from monkey_core.provenance import (
    DocumentRecord,
    ModelRecord,
    PassageRecord,
    ProvenanceRecord,
    ProvenanceRecorder,
    ReportRecord,
    collect_system_info,
    utc_now,
)

__all__ = [
    "SCHEMA_FILE_NAME",
    "ArtifactNames",
    "OriginalFile",
    "artifact_names",
    "build_record",
    "document_records",
    "passage_records",
    "provenance_schema",
    "sha256_bytes",
    "write_bundle",
]

SCHEMA_FILE_NAME = "provenance.schema.json"


@dataclass(frozen=True)
class OriginalFile:
    """An original uploaded file, as copied at submission."""

    file_name: str
    data: bytes


@dataclass(frozen=True)
class ArtifactNames:
    """Mirrored file names of one report: report HTML, provenance JSON and provenance zip."""

    stem: str
    report: str
    provenance: str
    bundle: str


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of data."""
    return hashlib.sha256(data).hexdigest()


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug if slug else "report"


def artifact_names(created: datetime, job_number: int, analysis: str) -> ArtifactNames:
    """Return names like 20261210-1432Z_J0042_interview-study_report.html (time in UTC)."""
    stem = f"{created.astimezone(UTC):%Y%m%d-%H%MZ}_J{job_number:04d}_{_slug(analysis)}"
    return ArtifactNames(
        stem=stem,
        report=f"{stem}_report.html",
        provenance=f"{stem}_provenance.json",
        bundle=f"{stem}_provenance.zip",
    )


def provenance_schema() -> dict[str, Any]:
    """Return the published JSON Schema of ProvenanceRecord."""
    return ProvenanceRecord.model_json_schema()


def _extracted_path(index: int) -> str:
    return f"extracted/{index + 1:03d}.md"


def _original_path(index: int, file_name: str) -> str:
    suffix = re.sub(r"[^A-Za-z0-9.]", "", PurePosixPath(file_name).suffix.lower())
    return f"originals/{index + 1:03d}{suffix}"


def document_records(
    docs: Sequence[ParsedDocument], originals: Mapping[str, OriginalFile]
) -> list[DocumentRecord]:
    """Describe each document; `originals` is keyed by doc_id and may omit documents."""
    records: list[DocumentRecord] = []
    for index, doc in enumerate(docs):
        original = originals.get(doc.doc_id)
        records.append(
            DocumentRecord(
                doc_id=doc.doc_id,
                file_name=doc.file_name,
                language=doc.language,
                characters=len(doc.markdown),
                extracted_path=_extracted_path(index),
                extracted_sha256=sha256_bytes(doc.markdown.encode("utf-8")),
                original_path=None
                if original is None
                else _original_path(index, original.file_name),
                original_sha256=None if original is None else sha256_bytes(original.data),
            )
        )
    return records


def passage_records(docs: Sequence[ParsedDocument]) -> list[PassageRecord]:
    """Describe every chunk; verbatim means markdown[start:end] equals the chunk text."""
    records: list[PassageRecord] = []
    for doc in docs:
        for chunk in doc.chunks:
            verbatim = (
                chunk.start is not None
                and chunk.end is not None
                and doc.markdown[chunk.start : chunk.end] == chunk.text
            )
            records.append(
                PassageRecord(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    chunk_index=chunk.chunk_index,
                    start=chunk.start if verbatim else None,
                    end=chunk.end if verbatim else None,
                    verbatim=verbatim,
                    sha256=sha256_bytes(chunk.text.encode("utf-8")),
                )
            )
    return records


def build_record(
    recorder: ProvenanceRecorder,
    *,
    job: str,
    analysis: str,
    created_at: str,
    code_version: str,
    models: Sequence[ModelRecord],
    settings: Mapping[str, Any],
    docs: Sequence[ParsedDocument],
    originals: Mapping[str, OriginalFile],
) -> ProvenanceRecord:
    """Assemble the provenance record; `report` stays None until write_bundle fills it in."""
    return ProvenanceRecord(
        job=job,
        analysis=analysis,
        created_at=created_at,
        finished_at=utc_now(),
        code_version=code_version,
        system=collect_system_info(),
        models=list(models),
        settings=dict(settings),
        documents=document_records(docs, originals),
        passages=passage_records(docs),
        events=list(recorder.events),
        cut_off_warnings=recorder.cut_off_warnings(),
    )


def write_bundle(
    record: ProvenanceRecord,
    *,
    out_dir: Path,
    names: ArtifactNames,
    report_html: str,
    docs: Sequence[ParsedDocument],
    originals: Mapping[str, OriginalFile],
    intermediate: Mapping[str, str],
) -> ProvenanceRecord:
    """Write the report, provenance JSON and zip into out_dir; return the record with its report checksum.

    The zip holds the report, the JSON, the schema, extracted/, originals/ and intermediate/<name>.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    report_bytes = report_html.encode("utf-8")
    (out_dir / names.report).write_bytes(report_bytes)
    final = record.model_copy(
        update={"report": ReportRecord(path=names.report, sha256=sha256_bytes(report_bytes))}
    )
    json_text = final.model_dump_json(indent=2)
    (out_dir / names.provenance).write_text(json_text, encoding="utf-8")
    by_id = {d.doc_id: d for d in docs}
    with zipfile.ZipFile(
        out_dir / names.bundle, "w", compression=zipfile.ZIP_DEFLATED
    ) as bundle:
        bundle.writestr(names.report, report_bytes)
        bundle.writestr(names.provenance, json_text)
        bundle.writestr(SCHEMA_FILE_NAME, json.dumps(provenance_schema(), indent=2))
        for entry in final.documents:
            bundle.writestr(entry.extracted_path, by_id[entry.doc_id].markdown)
            original = originals.get(entry.doc_id)
            if original is not None and entry.original_path is not None:
                bundle.writestr(entry.original_path, original.data)
        for name, text in intermediate.items():
            bundle.writestr(f"intermediate/{name}", text)
    return final
