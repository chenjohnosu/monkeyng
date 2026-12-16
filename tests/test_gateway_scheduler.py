"""Tests for gateway.scheduler: chat queue, job lease, idle rule and lease expiry."""

import asyncio

import pytest

from gateway.scheduler import GatewaySettings, LeaseError, Scheduler


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _scheduler(
    clock: Clock,
    *,
    shared_gpu: bool = True,
    idle_before_job_s: float = 60.0,
    lease_ttl_s: float = 600.0,
) -> Scheduler:
    settings = GatewaySettings(
        upstream_url="http://up",
        shared_gpu=shared_gpu,
        idle_before_job_s=idle_before_job_s,
        lease_ttl_s=lease_ttl_s,
        poll_s=0.01,
    )
    return Scheduler(settings, clock)


async def test_chat_requests_run_one_at_a_time_in_order() -> None:
    clock = Clock()
    s = _scheduler(clock)
    log: list[str] = []

    async def chat(name: str) -> None:
        async with s.chat_slot():
            log.append(f"start {name}")
            await asyncio.sleep(0.01)
            log.append(f"end {name}")

    await asyncio.gather(chat("a"), chat("b"), chat("c"))
    assert log == ["start a", "end a", "start b", "end b", "start c", "end c"]
    assert s.chat_waiting == 0
    assert s.chat_active == 0


async def test_lease_needs_idle_time_and_no_chat_when_gpu_is_shared() -> None:
    clock = Clock()
    s = _scheduler(clock, idle_before_job_s=60.0)

    assert s.try_lease("J1") == (True, "granted")
    assert await s.release("J1") is True

    async with s.chat_slot():
        assert s.try_lease("J1") == (False, "chat is in progress")

    clock.now += 59
    assert s.try_lease("J1") == (False, "waiting for 60 s without chat")

    clock.now += 1
    assert s.try_lease("J1") == (True, "granted")
    assert s.try_lease("J1") == (True, "already held")
    assert s.try_lease("J2") == (False, "another job holds the lease")


async def test_lease_holds_chat_until_released() -> None:
    clock = Clock()
    s = _scheduler(clock)

    assert s.try_lease("J1") == (True, "granted")
    entered = asyncio.Event()

    async def chat() -> None:
        async with s.chat_slot():
            entered.set()

    task = asyncio.create_task(chat())
    await asyncio.sleep(0.05)
    assert not entered.is_set()
    assert s.status()["chat_waiting"] == 1

    assert await s.release("J1") is True
    await asyncio.wait_for(task, 1)
    assert entered.is_set()


async def test_unshared_gpu_never_holds_chat_or_waits_for_idle() -> None:
    clock = Clock()
    s = _scheduler(clock, shared_gpu=False)

    async with s.chat_slot():
        assert s.try_lease("J1") == (True, "granted")

    async with s.chat_slot():
        pass

    assert s.lease is not None


async def test_job_slot_requires_the_lease_and_serializes_job_requests() -> None:
    clock = Clock()
    s = _scheduler(clock)

    with pytest.raises(LeaseError):
        async with s.job_slot("J1"):
            pass

    assert s.try_lease("J1") == (True, "granted")
    log: list[str] = []

    async def job(name: str) -> None:
        async with s.job_slot("J1"):
            log.append(f"start {name}")
            await asyncio.sleep(0.01)
            log.append(f"end {name}")

    await asyncio.gather(job("a"), job("b"))
    assert log == ["start a", "end a", "start b", "end b"]

    with pytest.raises(LeaseError):
        async with s.job_slot("J2"):
            pass


async def test_idle_lease_expires_but_not_during_a_job_request() -> None:
    clock = Clock()
    s = _scheduler(clock, lease_ttl_s=600.0)

    assert s.try_lease("J1") == (True, "granted")

    async with s.job_slot("J1"):
        clock.now += 10_000
        assert s.status()["job"]["job_id"] == "J1"

    clock.now += 599
    assert s.renew("J1") is True

    clock.now += 600
    assert s.renew("J1") is False
    assert s.status()["job"] is None

    async with s.chat_slot():
        pass


async def test_status_reports_queue_and_lease() -> None:
    clock = Clock()
    s = _scheduler(clock, idle_before_job_s=30.0)

    assert s.status() == {
        "shared_gpu": True,
        "idle_before_job_s": 30.0,
        "chat_waiting": 0,
        "chat_active": 0,
        "idle_s": None,
        "job": None,
    }

    async with s.chat_slot():
        pass

    clock.now += 45
    assert s.try_lease("J7") == (True, "granted")
    clock.now += 5

    assert s.status()["idle_s"] == 50.0
    assert s.status()["job"] == {
        "job_id": "J7",
        "held_s": 5.0,
        "active_requests": 0,
    }


async def test_waiting_for_chat_holds_back_the_next_job() -> None:
    clock = Clock()
    s = _scheduler(clock, idle_before_job_s=60.0)
    await asyncio.wait_for(s.wait_for_chat(), 1)  # nothing holds chat
    clock.now += 60.0
    assert s.try_lease("J1")[0]
    waiting = asyncio.create_task(s.wait_for_chat())
    await asyncio.sleep(0.03)
    assert not waiting.done()
    assert s.chat_waiting == 1
    await s.release("J1")
    assert s.try_lease("J2") == (False, "chat is in progress")
    await asyncio.wait_for(waiting, 1)
    assert s.chat_waiting == 0
    assert s.idle_s() == 0
    assert s.try_lease("J2")[0] is False
