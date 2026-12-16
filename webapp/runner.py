"""The job queue: starts waiting jobs one at a time and records how each one ended."""

from __future__ import annotations

import asyncio
import traceback
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import aiohttp

from gateway.client import GatewayClient
from webapp.executor import JobExecutor, Progress
from webapp.jobs import INTERRUPTED, Job, JobStore

__all__ = ["JobRunner"]

_GATEWAY_ERRORS = (aiohttp.ClientError, TimeoutError)


class JobRunner:
    """Runs jobs from a JobStore in two lanes: GPU jobs hold the gateway's lease, others do not."""

    def __init__(
        self, store: JobStore, executor: JobExecutor, gateway: GatewayClient, *, renew_s: float = 30.0
    ) -> None:
        self.store = store
        self.executor = executor
        self.gateway = gateway
        self.renew_s = renew_s
        self.progress: dict[int, Progress] = {}
        self._wake = {True: asyncio.Event(), False: asyncio.Event()}
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._cancelled: dict[int, str] = {}
        self._lanes: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        """Fail jobs a previous process left running, free their lease, and start both lanes."""
        for job in self.store.fail_interrupted():
            with suppress(*_GATEWAY_ERRORS):
                await self.gateway.release(job.label)
        self._lanes = [asyncio.create_task(self._lane(uses_gpu)) for uses_gpu in (True, False)]

    async def stop(self) -> None:
        """Stop both lanes; a running job is marked failed, waiting jobs stay queued."""
        for lane in self._lanes:
            lane.cancel()
        await asyncio.gather(*self._lanes, return_exceptions=True)
        self._lanes.clear()

    def wake(self) -> None:
        """Tell the lanes that a job was added."""
        for event in self._wake.values():
            event.set()

    async def cancel(self, number: int, reason: str) -> None:
        """Cancel a waiting or running job and wait until it has stopped."""
        task = self._tasks.get(number)
        if task is not None:
            self._cancelled[number] = reason
            task.cancel()
            await asyncio.wait({task})
            del self._cancelled[number]
        job = self.store.get(number)
        if job is not None and job.state == "waiting":
            self.store.mark_ended(number, "cancelled", reason)

    async def _lane(self, uses_gpu: bool) -> None:
        wake = self._wake[uses_gpu]
        while True:
            wake.clear()
            job = self.store.next_waiting(uses_gpu)
            if job is None:
                await wake.wait()
                continue
            task = asyncio.create_task(self._process(job))
            self._tasks[job.number] = task
            try:
                await asyncio.wait({task})
            finally:
                task.cancel()  # does nothing unless the lane itself is being stopped
                await asyncio.wait({task})
                del self._tasks[job.number]
                self.progress.pop(job.number, None)

    async def _process(self, job: Job) -> None:
        """Run one job to its end; every outcome is recorded in the store."""
        number, limit = job.number, self.store.limits.max_run_s
        timer = asyncio.timeout(None)
        try:
            async with self._lease(job), timer:
                current = self.store.get(number)
                if current is None or current.state != "waiting":
                    return  # cancelled or deleted just before it started
                timer.reschedule(asyncio.get_running_loop().time() + limit)
                self.store.mark_running(number)
                result = await self.executor.run(
                    job, self.store.folder(number), lambda p: self.progress.__setitem__(number, p)
                )
            self.store.mark_done(number, stem=result.stem, failed_steps=result.failed_steps)
        except asyncio.CancelledError:
            current = self.store.get(number)
            if number in self._cancelled:
                self.store.mark_ended(number, "cancelled", self._cancelled[number])
            elif current is not None and current.state == "running":
                self.store.mark_ended(number, "failed", INTERRUPTED)
        except Exception as exc:
            message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            if timer.expired():
                message = f"The job took longer than {limit / 3600:g} hours and was stopped."
            self.store.mark_ended(number, "failed", message, traceback.format_exc())
        finally:
            # Clear progress with the terminal state, not in the lane's finally: an
            # observer may see "done" before the lane resumes, and must not see
            # stale progress then.
            self.progress.pop(number, None)

    @asynccontextmanager
    async def _lease(self, job: Job) -> AsyncIterator[None]:
        """Hold the gateway's job lease while a GPU job runs; always give it back."""
        if not job.uses_gpu:
            yield
            return
        keeper: asyncio.Task[None] | None = None
        try:
            await self._wait_for_lease(job)
            keeper = asyncio.create_task(self._keep_lease(job.label))
            yield
        finally:
            if keeper is not None:
                keeper.cancel()
                with suppress(asyncio.CancelledError):
                    await keeper
            with suppress(*_GATEWAY_ERRORS):
                await self.gateway.release(job.label)

    async def _wait_for_lease(self, job: Job) -> None:
        while True:
            try:
                await self.gateway.wait_for_lease(
                    job.label,
                    on_wait=lambda reason: self.progress.__setitem__(job.number, Progress(message=reason)),
                )
            except _GATEWAY_ERRORS:
                self.progress[job.number] = Progress(message="the model gateway is not reachable")
            else:
                return
            await asyncio.sleep(self.gateway.poll_s)

    async def _keep_lease(self, label: str) -> None:
        while True:
            await asyncio.sleep(self.renew_s)
            try:
                held = await self.gateway.renew(label)
            except _GATEWAY_ERRORS:
                continue
            if not held:
                with suppress(*_GATEWAY_ERRORS):
                    await self.gateway.try_lease(label)
