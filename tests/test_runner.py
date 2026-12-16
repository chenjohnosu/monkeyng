"""Tests for the job queue, with a real gateway and a scripted executor."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer

from gateway.client import GatewayClient
from gateway.scheduler import GatewaySettings, Scheduler
from gateway.server import create_app
from tests.test_jobs import NEW
from webapp.executor import JobResult, Progress
from webapp.jobs import Job, JobStore, Limits, NewJob
from webapp.runner import JobRunner


class ScriptedExecutor:
    """Runs until told to finish; records which jobs started and what the lease looked like."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler = scheduler
        self.started: list[str] = []
        self.lease_holders: list[str | None] = []
        self.finish = asyncio.Event()
        self.error: Exception | None = None

    async def run(
        self, job: Job, folder: Path, on_progress: Callable[[Progress], None]
    ) -> JobResult:
        self.started.append(job.label)
        lease = self.scheduler.status()["job"]
        self.lease_holders.append(lease["job_id"] if lease else None)
        (folder / "output").mkdir()
        on_progress(Progress(0, "Working"))
        await self.finish.wait()
        if self.error is not None:
            raise self.error
        return JobResult("STEM", ("Quotes",))


class Bench:
    """A runner with its store, executor and gateway."""

    def __init__(self, root: Path, url: str, scheduler: Scheduler, limits: Limits) -> None:
        self.scheduler = scheduler
        self.store = JobStore(root, limits)
        self.executor = ScriptedExecutor(scheduler)
        self.gateway = GatewayClient(url, poll_s=0.01)
        self.runner = JobRunner(self.store, self.executor, self.gateway, renew_s=0.01)

    def submit(self, new: NewJob = NEW) -> int:
        with self.store.staging() as staged:
            job = self.store.create(new, staged)
        self.runner.wake()
        return job.number

    def state(self, number: int) -> str:
        job = self.store.get(number)
        return job.state if job else "gone"

    async def until(self, number: int, state: str) -> Job:
        for _ in range(300):
            if self.state(number) == state:
                break
            await asyncio.sleep(0.01)
        job = self.store.get(number)
        assert job is not None
        assert job.state == state, job
        return job


@pytest.fixture
def limits() -> Limits:
    return Limits(max_active_per_user=5)


@pytest.fixture
async def bench(tmp_path: Path, limits: Limits) -> AsyncIterator[Bench]:
    scheduler = Scheduler(GatewaySettings(idle_before_job_s=0.0, poll_s=0.01))
    async with TestServer(create_app(scheduler=scheduler)) as server:
        bench = Bench(tmp_path, str(server.make_url("/")), scheduler, limits)
        yield bench
        await bench.runner.stop()
        await bench.gateway.aclose()


async def test_gpu_jobs_run_one_at_a_time_holding_the_lease(bench: Bench) -> None:
    await bench.runner.start()
    first, second = bench.submit(), bench.submit()
    await bench.until(first, "running")
    await asyncio.sleep(0.05)  # several lease renewals
    assert bench.executor.started == ["J0001"]
    assert bench.runner.progress[first] == Progress(0, "Working")
    bench.executor.finish.set()
    done = await bench.until(second, "done")
    assert (done.stem, done.failed_steps) == ("STEM", ("Quotes",))
    assert bench.executor.lease_holders == ["J0001", "J0002"]
    assert bench.scheduler.status()["job"] is None
    assert bench.runner.progress == {}


async def test_jobs_wait_while_chat_is_busy_but_cpu_jobs_do_not(bench: Bench) -> None:
    await bench.runner.start()
    async with bench.scheduler.chat_slot():
        gpu = bench.submit()
        cpu = bench.submit(replace(NEW, uses_gpu=False))
        await bench.until(cpu, "running")
        await asyncio.sleep(0.05)
        assert bench.state(gpu) == "waiting"
        assert bench.runner.progress[gpu].message == "chat is in progress"
        assert bench.executor.lease_holders == [None]
    await bench.until(gpu, "running")


async def test_waiting_and_running_jobs_can_be_cancelled(bench: Bench) -> None:
    await bench.runner.start()
    first, second = bench.submit(), bench.submit()
    await bench.until(first, "running")
    await bench.runner.cancel(second, "Cancelled by the user.")
    assert bench.state(second) == "cancelled"
    await bench.runner.cancel(first, "Cancelled by the user.")
    job = bench.store.get(first)
    assert job is not None
    assert (job.state, job.message) == ("cancelled", "Cancelled by the user.")
    assert [p.name for p in bench.store.folder(first).iterdir()] == ["error.log"]
    assert bench.scheduler.status()["job"] is None
    await bench.until(bench.submit(), "running")  # the queue goes on


async def test_a_failure_is_logged_and_frees_the_lease(bench: Bench) -> None:
    bench.executor.error = RuntimeError("Ollama is down\nmore")
    bench.executor.finish.set()
    await bench.runner.start()
    job = await bench.until(bench.submit(), "failed")
    assert job.message == "Ollama is down"
    log = (bench.store.folder(job.number) / "error.log").read_text(encoding="utf-8")
    assert "Traceback" in log
    assert bench.scheduler.status()["job"] is None


@pytest.mark.parametrize("limits", [Limits(max_run_s=0.05)])
async def test_a_job_over_the_time_limit_is_stopped(bench: Bench) -> None:
    await bench.runner.start()
    job = await bench.until(bench.submit(), "failed")
    assert "took longer than" in job.message


async def test_restart_fails_the_running_job_and_keeps_the_queue(bench: Bench) -> None:
    await bench.runner.start()
    first, second = bench.submit(), bench.submit()
    await bench.until(first, "running")
    await bench.runner.stop()
    assert (bench.state(first), bench.state(second)) == ("failed", "waiting")
    assert bench.scheduler.status()["job"] is None
    await bench.runner.start()
    await bench.until(second, "running")


async def test_start_frees_the_lease_of_a_crashed_run(bench: Bench) -> None:
    number = bench.submit()
    bench.store.mark_running(number)
    assert bench.scheduler.try_lease("J0001")[0]
    await bench.runner.start()
    assert bench.state(number) == "failed"
    assert bench.scheduler.status()["job"] is None
