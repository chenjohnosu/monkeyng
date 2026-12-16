"""Provenance record models and the recorder that collects events while a report runs."""

from __future__ import annotations

import platform
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from importlib import metadata
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

__all__ = [
    "PROVENANCE_FORMAT_VERSION",
    "CacheReuseEvent",
    "DocumentRecord",
    "LLMCallEvent",
    "ModelRecord",
    "PassageRecord",
    "ProvenanceEvent",
    "ProvenanceRecord",
    "ProvenanceRecorder",
    "ReportRecord",
    "StepEvent",
    "TruncationEvent",
    "collect_system_info",
    "current_recorder",
    "estimate_tokens",
    "recording",
    "utc_now",
]

PROVENANCE_FORMAT_VERSION = "1.0"
_LIBRARIES: tuple[str, ...] = (
    "monkey-core", "pydantic", "aiohttp", "docling", "jieba", "scikit-learn", "bertopic",
    "sentence-transformers",
)


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string with seconds precision."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def estimate_tokens(text: str) -> int:
    """Rough token count: one per CJK character, one per four other characters."""
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    return cjk + (len(text) - cjk) // 4


def collect_system_info() -> dict[str, str]:
    """Return Python, platform and library versions; missing libraries read "not installed"."""
    info: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for name in _LIBRARIES:
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = "not installed"
    return info


class StepEvent(BaseModel):
    """A report step starting or finishing."""

    kind: Literal["step"] = "step"
    seq: int
    step: str
    phase: Literal["start", "end"]
    at: str
    failed: bool = False
    error: str | None = None


class LLMCallEvent(BaseModel):
    """One completed model request: exactly what was sent and received."""

    kind: Literal["llm_call"] = "llm_call"
    seq: int
    step: str
    model: str
    role: str
    system_prompt: str
    prompt: str
    response: str
    structured: bool
    options: dict[str, Any] = Field(default_factory=dict)
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    started_at: str
    duration_s: float
    attempts: int = 1
    retry_reasons: list[str] = Field(default_factory=list)
    done_reason: str | None = None
    input_cut_off: bool = False
    output_cut_off: bool = False


class CacheReuseEvent(BaseModel):
    """A stage result taken from the cache instead of the model."""

    kind: Literal["cache_reuse"] = "cache_reuse"
    seq: int
    step: str
    stage: str
    model: str
    fingerprint: str
    content_hash: str
    created_at: str | None
    value: dict[str, Any]


class TruncationEvent(BaseModel):
    """Input text that was shortened before it was sent to a model."""

    kind: Literal["truncation"] = "truncation"
    seq: int
    step: str
    doc_id: str
    reason: str
    kept_chars: int
    total_chars: int


ProvenanceEvent = Annotated[
    StepEvent | LLMCallEvent | CacheReuseEvent | TruncationEvent,
    Field(discriminator="kind"),
]


class ModelRecord(BaseModel):
    """A model used by the report, by role."""

    role: str
    name: str
    digest: str | None = None


class DocumentRecord(BaseModel):
    """One source document: original file and extracted text, both by relative path and SHA-256."""

    doc_id: str
    file_name: str
    language: str
    characters: int
    extracted_path: str
    extracted_sha256: str
    original_path: str | None = None
    original_sha256: str | None = None


class PassageRecord(BaseModel):
    """One passage and its position in the extracted text (end exclusive)."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    start: int | None
    end: int | None
    verbatim: bool
    sha256: str


class ReportRecord(BaseModel):
    """The rendered report file."""

    path: str
    sha256: str


class ProvenanceRecord(BaseModel):
    """The official provenance record of one report."""

    format_version: str = PROVENANCE_FORMAT_VERSION
    schema_path: str = "provenance.schema.json"
    job: str
    analysis: str
    created_at: str
    finished_at: str
    code_version: str
    system: dict[str, str]
    models: list[ModelRecord]
    settings: dict[str, Any]
    documents: list[DocumentRecord]
    passages: list[PassageRecord]
    events: list[ProvenanceEvent]
    cut_off_warnings: list[str] = Field(default_factory=list)
    report: ReportRecord | None = None


class ProvenanceRecorder:
    """Collects provenance events in order. Make it current with `recording(...)`."""

    events: list[StepEvent | LLMCallEvent | CacheReuseEvent | TruncationEvent]
    step: str

    def __init__(self) -> None:
        self.events = []
        self.step = ""

    def _next_seq(self) -> int:
        return len(self.events) + 1

    def begin_step(self, step: str) -> None:
        """Mark the start of a report step; later events carry this step name."""
        self.step = step
        self.events.append(
            StepEvent(seq=self._next_seq(), step=step, phase="start", at=utc_now())
        )

    def end_step(self, *, failed: bool = False, error: str | None = None) -> None:
        """Mark the end of the current step."""
        self.events.append(
            StepEvent(
                seq=self._next_seq(),
                step=self.step,
                phase="end",
                at=utc_now(),
                failed=failed,
                error=error,
            )
        )
        self.step = ""

    def record_llm_call(self, **fields: Any) -> LLMCallEvent:
        """Append an LLMCallEvent built from the given fields (seq and step are filled in)."""
        event = LLMCallEvent(seq=self._next_seq(), step=self.step, **fields)
        self.events.append(event)
        return event

    def record_cache_reuse(self, **fields: Any) -> CacheReuseEvent:
        """Append a CacheReuseEvent built from the given fields (seq and step are filled in)."""
        event = CacheReuseEvent(seq=self._next_seq(), step=self.step, **fields)
        self.events.append(event)
        return event

    def record_truncation(self, **fields: Any) -> TruncationEvent:
        """Append a TruncationEvent built from the given fields (seq and step are filled in)."""
        event = TruncationEvent(seq=self._next_seq(), step=self.step, **fields)
        self.events.append(event)
        return event

    def cut_off_warnings(self) -> list[str]:
        """Return one plain-language warning per event whose input or output was cut off."""
        warnings: list[str] = []
        for e in self.events:
            if isinstance(e, LLMCallEvent):
                if e.input_cut_off:
                    warnings.append(
                        f"Step '{e.step}', request {e.seq}: the input was probably longer than "
                        "the model's context window and may have been cut off."
                    )
                if e.output_cut_off:
                    warnings.append(
                        f"Step '{e.step}', request {e.seq}: the model's answer was cut off "
                        "at its length limit."
                    )
            elif isinstance(e, TruncationEvent):
                warnings.append(
                    f"Step '{e.step}': document {e.doc_id} was shortened to {e.kept_chars} of "
                    f"{e.total_chars} characters ({e.reason})."
                )
        return warnings


_CURRENT: ContextVar[ProvenanceRecorder | None] = ContextVar("monkey_provenance", default=None)


def current_recorder() -> ProvenanceRecorder | None:
    """Return the recorder made current by `recording(...)`, or None."""
    return _CURRENT.get()


@contextmanager
def recording(recorder: ProvenanceRecorder) -> Iterator[ProvenanceRecorder]:
    """Make `recorder` current for the enclosed block, restoring the previous one afterwards."""
    token = _CURRENT.set(recorder)
    try:
        yield recorder
    finally:
        _CURRENT.reset(token)
