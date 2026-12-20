"""Bounded, opt-in waiting ahead of Chat Completions admission."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

MAX_WAITERS = 16
MAX_QUEUED_BYTES = 128 * 1024 * 1024


class WaitUnavailable(Exception):
    pass


@dataclass
class _Group:
    active: int = 0
    waiting: deque[asyncio.Event] = field(default_factory=deque)

    def wake_next(self) -> None:
        if self.waiting:
            self.waiting[0].set()


class Capacity:
    def __init__(self) -> None:
        self.groups: dict[str, _Group] = {}
        self.queued_bytes = 0
        self.queued = 0

    @asynccontextmanager
    async def slot(
        self,
        model: str,
        slots: int,
        wait: float,
        size: int,
        connected: Callable[[], bool],
    ) -> AsyncIterator[None]:
        group = self.groups.setdefault(model, _Group())
        try:
            if wait and slots > 0 and (group.active >= slots or group.waiting):
                await self._wait(group, slots, wait, size, connected)
            if wait and not connected():
                raise ConnectionResetError()
            group.active += 1
            group.wake_next()
            try:
                yield
            finally:
                group.active -= 1
        finally:
            group.wake_next()
            if not group.active and not group.waiting:
                del self.groups[model]

    async def _wait(
        self,
        group: _Group,
        slots: int,
        wait: float,
        size: int,
        connected: Callable[[], bool],
    ) -> None:
        if self.queued >= MAX_WAITERS or self.queued_bytes + size > MAX_QUEUED_BYTES:
            raise WaitUnavailable("The model wait list is full. Try again later.")
        turn = asyncio.Event()
        group.waiting.append(turn)
        self.queued += 1
        self.queued_bytes += size
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait
        try:
            while True:
                if not connected():
                    raise ConnectionResetError()
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise WaitUnavailable("The model is still busy. Try again later.")
                if group.waiting[0] is turn and group.active < slots:
                    return
                turn.clear()
                try:
                    await asyncio.wait_for(turn.wait(), min(remaining, 0.25))
                except TimeoutError:
                    pass
        finally:
            group.waiting.remove(turn)
            self.queued -= 1
            self.queued_bytes -= size
