"""Who may use the GPU next: chat requests one at a time, and one job lease that holds chat."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any

__all__ = ["GatewaySettings", "Lease", "LeaseError", "Scheduler"]


@dataclass(frozen=True)
class GatewaySettings:
    """Gateway settings.

    shared_gpu: chat and jobs share one GPU, so a job lease holds chat. Turn off when jobs move to SLURM.
    idle_before_job_s: a lease is granted only after this long without chat activity (shared GPU only).
    lease_ttl_s: a lease with no activity for this long expires, so a crashed job cannot hold chat forever.
    poll_s: how often held chat requests recheck an expiring lease.
    """

    upstream_url: str = "http://host.docker.internal:11434"
    shared_gpu: bool = True
    idle_before_job_s: float = 60.0
    lease_ttl_s: float = 600.0
    poll_s: float = 1.0


@dataclass
class Lease:
    """The single job lease."""

    job_id: str
    granted_at: float
    last_activity: float


class LeaseError(Exception):
    """Raised when a request names a job that does not hold the lease."""


class Scheduler:
    """Chat queue and job lease. All times come from `clock` (seconds, monotonic)."""

    def __init__(self, settings: GatewaySettings, clock: Callable[[], float] = time.monotonic) -> None:
        self.settings = settings
        self.clock = clock
        self.chat_waiting = 0
        self.chat_active = 0
        self.job_active = 0
        self.last_chat: float | None = None
        self.lease: Lease | None = None
        self._chat_lock = asyncio.Lock()
        self._job_lock = asyncio.Lock()
        self._changed = asyncio.Condition()

    def _current_lease(self) -> Lease | None:
        """Return the lease, dropping it first if it has expired (never while a job request runs)."""
        lease = self.lease
        if (
            lease is not None
            and self.job_active == 0
            and self.clock() - lease.last_activity >= self.settings.lease_ttl_s
        ):
            self.lease = None
            return None
        return lease

    def _chat_held(self) -> bool:
        return self.settings.shared_gpu and self._current_lease() is not None

    def idle_s(self) -> float | None:
        """Seconds since the last chat activity, or None if no chat has been seen."""
        if self.last_chat is None:
            return None
        return self.clock() - self.last_chat

    async def _notify(self) -> None:
        async with self._changed:
            self._changed.notify_all()

    async def _until_chat_is_free(self) -> None:
        """Wait until no job lease holds chat (shared GPU only)."""
        async with self._changed:
            while self._chat_held():
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._changed.wait(), timeout=self.settings.poll_s)

    async def wait_for_chat(self) -> None:
        """Wait like a chat request until no job lease holds chat, without sending a request.

        It counts as a waiting chat, so the next job cannot start before the message is sent.
        """
        self.chat_waiting += 1
        try:
            await self._until_chat_is_free()
        finally:
            self.chat_waiting -= 1
            self.last_chat = self.clock()

    @asynccontextmanager
    async def chat_slot(self) -> AsyncIterator[None]:
        """Wait until no job lease holds chat (shared GPU only), then run alone among chat requests."""
        self.chat_waiting += 1
        self.last_chat = self.clock()
        waiting = True
        try:
            await self._until_chat_is_free()
            async with self._chat_lock:
                self.chat_waiting -= 1
                waiting = False
                self.chat_active += 1
                try:
                    yield
                finally:
                    self.chat_active -= 1
                    self.last_chat = self.clock()
        finally:
            if waiting:
                self.chat_waiting -= 1

    def try_lease(self, job_id: str) -> tuple[bool, str]:
        """Grant the lease to job_id if allowed; return (granted, reason)."""
        now = self.clock()
        lease = self._current_lease()
        if lease is not None:
            if lease.job_id == job_id:
                lease.last_activity = now
                return (True, "already held")
            return (False, "another job holds the lease")
        if self.settings.shared_gpu:
            if self.chat_waiting > 0 or self.chat_active > 0:
                return (False, "chat is in progress")
            idle = self.idle_s()
            if idle is not None and idle < self.settings.idle_before_job_s:
                return (False, f"waiting for {self.settings.idle_before_job_s:g} s without chat")
        self.lease = Lease(job_id, granted_at=now, last_activity=now)
        return (True, "granted")

    def renew(self, job_id: str) -> bool:
        """Mark the lease holder as alive; False if job_id does not hold the lease."""
        lease = self._current_lease()
        if lease is None or lease.job_id != job_id:
            return False
        lease.last_activity = self.clock()
        return True

    async def release(self, job_id: str) -> bool:
        """Release the lease held by job_id and wake held chat; False if it was not held."""
        lease = self._current_lease()
        if lease is None or lease.job_id != job_id:
            return False
        self.lease = None
        await self._notify()
        return True

    @asynccontextmanager
    async def job_slot(self, job_id: str) -> AsyncIterator[None]:
        """Run one request for the lease holder, alone among job requests; LeaseError otherwise."""
        if not self.renew(job_id):
            raise LeaseError(f"Job {job_id} does not hold the GPU lease.")
        async with self._job_lock:
            self.job_active += 1
            try:
                yield
            finally:
                self.job_active -= 1
                lease = self.lease
                if lease is not None and lease.job_id == job_id:
                    lease.last_activity = self.clock()

    def status(self) -> dict[str, Any]:
        """Return a JSON-ready snapshot of the queues and the lease."""
        lease = self._current_lease()
        idle = self.idle_s()
        return {
            "shared_gpu": self.settings.shared_gpu,
            "idle_before_job_s": self.settings.idle_before_job_s,
            "chat_waiting": self.chat_waiting,
            "chat_active": self.chat_active,
            "idle_s": None if idle is None else round(idle, 1),
            "job": None
            if lease is None
            else {
                "job_id": lease.job_id,
                "held_s": round(self.clock() - lease.granted_at, 1),
                "active_requests": self.job_active,
            },
        }
