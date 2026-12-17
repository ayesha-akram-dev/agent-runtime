"""Time sources.

Every deadline in the runtime is read through a Clock so that tests can run
without sleeping and a benchmark can be replayed to the microsecond.
"""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """A monotonic source of seconds."""

    def now(self) -> float:  # pragma: no cover - protocol declaration
        ...


class SystemClock:
    """Wall-clock time, monotonic so that it never moves backwards."""

    __slots__ = ()

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class ManualClock:
    """A clock that only moves when the test tells it to."""

    __slots__ = ("_now",)

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("a clock cannot move backwards")
        self._now += float(seconds)
        return self._now

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)
