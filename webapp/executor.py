"""Runs one report job. Kept apart from the queue so another executor can replace it."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from gateway.server import JOB_HEADER
from monkey_core.cache import DiskStageCache
from monkey_core.llm_client import OllamaClient
from monkey_core.ports import LLMProvider, RoleName
from monkey_core.provenance import ModelRecord, StepEvent
from monkey_core.topics import select_embedding_model_name
from webapp.jobs import Job
from webapp.openwebui_api import load_documents
from webapp.pipeline import PRESETS, TOPICS, Settings, produce_report

__all__ = ["ExecutorSettings", "JobExecutor", "JobResult", "LocalExecutor", "Progress"]

_MODEL_ROLES: tuple[tuple[str, RoleName], ...] = (("synthesis", "synthesis"), ("fast", "structure"))


@dataclass(frozen=True)
class Progress:
    """Where a running job is: the index of the current step and a short message."""

    step: int = -1
    message: str = ""


@dataclass(frozen=True)
class JobResult:
    """A finished report: the shared stem of its file names and the titles of failed steps."""

    stem: str
    failed_steps: tuple[str, ...] = ()


class JobExecutor(Protocol):
    """Turns folder/input into a report in folder/output. Cancelling the call stops the job."""

    async def run(
        self, job: Job, folder: Path, on_progress: Callable[[Progress], None]
    ) -> JobResult:
        """Run the job; raise if no report could be made."""
        ...


@dataclass(frozen=True)
class ExecutorSettings:
    """What the local executor needs to run an analysis."""

    ollama_url: str = "http://monkey-gateway:11434"
    synthesis_model: str = "gemma4:31b-it-qat"
    fast_model: str = "gemma4:31b-it-qat"
    num_ctx: int = 24576
    cache_dir: str = "./.monkey_cache"
    lexicon_dir: str = "./lexicon"
    code_version: str = "unknown"


class LocalExecutor:
    """Runs jobs inside this process; model requests carry the job's number to the gateway."""

    def __init__(self, settings: ExecutorSettings, llm: LLMProvider | None = None) -> None:
        self._settings = settings
        self._llm = llm

    async def run(
        self, job: Job, folder: Path, on_progress: Callable[[Progress], None]
    ) -> JobResult:
        """Run the job's preset over the copied documents and write the report files."""
        if self._llm is not None:
            return await self._run(job, folder, on_progress, self._llm, {}, "")
        async with OllamaClient(
            base_url=self._settings.ollama_url,
            synthesis_model=self._settings.synthesis_model,
            fast_chunk_model=self._settings.fast_model,
            num_ctx=self._settings.num_ctx,
            headers={JOB_HEADER: job.label},
        ) as client:
            digests = await client.model_digests() if job.uses_gpu else {}
            version = await client.server_version() if job.uses_gpu else ""
            return await self._run(job, folder, on_progress, client, digests, version)

    async def _run(
        self,
        job: Job,
        folder: Path,
        on_progress: Callable[[Progress], None],
        llm: LLMProvider,
        digests: dict[str, str],
        ollama_version: str,
    ) -> JobResult:
        preset = PRESETS[job.preset]
        on_progress(Progress(message="Reading the documents"))
        docs, originals, groups = await asyncio.to_thread(load_documents, folder / "input")
        step = -1

        def on_step(index: int) -> None:
            nonlocal step
            step = index
            on_progress(Progress(step, preset.steps[index].title))

        def progress(message: str) -> None:
            on_progress(Progress(step, message))

        models: list[ModelRecord] = []
        if job.uses_gpu:
            for label, role in _MODEL_ROLES:
                name = llm.model_for_role(role)
                models.append(ModelRecord(role=label, name=name, digest=digests.get(name)))
        if TOPICS in preset.steps:
            models.append(ModelRecord(role="embedding", name=select_embedding_model_name(docs)))
        names, record = await produce_report(
            job.preset,
            docs,
            Settings(
                llm,
                DiskStageCache(self._settings.cache_dir),
                self._settings.lexicon_dir,
                self._settings.num_ctx,
                job.research_question,
                job.topic,
                job.terms,
                groups,
            ),
            title=f"{job.kb_name}: {preset.title}",
            job_number=job.number,
            code_version=self._settings.code_version,
            models=models,
            originals=originals,
            out_dir=folder / "output",
            on_step=on_step,
            progress=progress,
            ollama_version=ollama_version,
        )
        failed = {e.step: e.error for e in record.events if isinstance(e, StepEvent) and e.failed}
        if failed and len(failed) == len(preset.steps):
            raise RuntimeError("\n".join(f"{s.key}: {failed[s.key]}" for s in preset.steps))
        return JobResult(names.stem, tuple(s.title for s in preset.steps if s.key in failed))
