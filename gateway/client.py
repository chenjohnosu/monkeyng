"""Client for the gateway's job lease, used by the job service."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import aiohttp

__all__ = ["GatewayClient"]


class GatewayClient:
    """Take, renew and release the gateway's job lease, and read its status."""

    def __init__(self, base_url: str, *, poll_s: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_s = poll_s
        self._session: aiohttp.ClientSession | None = None

    def _session_or_new(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        return self._session

    async def aclose(self) -> None:
        """Close the HTTP session if one was opened (idempotent)."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def __aenter__(self) -> GatewayClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def status(self) -> dict[str, Any]:
        """Return the gateway's status snapshot."""
        async with self._session_or_new().get(f"{self.base_url}/gateway/status") as response:
            response.raise_for_status()
            return dict(await response.json())

    async def try_lease(self, job_id: str) -> tuple[bool, str]:
        """Ask once for the lease; return (granted, reason)."""
        async with self._session_or_new().post(
            f"{self.base_url}/gateway/lease", json={"job_id": job_id}
        ) as response:
            if response.status not in (200, 409):
                response.raise_for_status()
            body = await response.json()
            return (bool(body.get("granted")), str(body.get("reason", "")))

    async def wait_for_lease(
        self, job_id: str, *, on_wait: Callable[[str], None] | None = None
    ) -> None:
        """Ask for the lease every poll_s seconds until it is granted; report each refusal to on_wait."""
        while True:
            granted, reason = await self.try_lease(job_id)
            if granted:
                return
            if on_wait is not None:
                on_wait(reason)
            await asyncio.sleep(self.poll_s)

    async def renew(self, job_id: str) -> bool:
        """Keep the lease alive; False if this job does not hold it."""
        async with self._session_or_new().post(f"{self.base_url}/gateway/lease/{job_id}/renew") as response:
            if response.status == 404:
                return False
            response.raise_for_status()
            return True

    async def release(self, job_id: str) -> bool:
        """Give the lease back; False if this job did not hold it."""
        async with self._session_or_new().delete(f"{self.base_url}/gateway/lease/{job_id}") as response:
            if response.status == 404:
                return False
            response.raise_for_status()
            return True
