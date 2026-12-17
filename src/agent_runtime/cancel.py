"""Cooperative cancellation."""

from __future__ import annotations

import threading


class Cancellation:
    """A thread-safe flag the caller can set to stop a run.

    The runtime checks it before every model call and after every tool call.
    It cannot interrupt a tool that is already blocking - a tool that wants to
    be interruptible should accept a ``cancel`` argument and poll it.
    """

    __slots__ = ("_event", "_reason")

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason: str | None = None

    def cancel(self, reason: str = "cancelled by caller") -> None:
        self._reason = reason
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        return self._reason

    def __bool__(self) -> bool:
        return self._event.is_set()
