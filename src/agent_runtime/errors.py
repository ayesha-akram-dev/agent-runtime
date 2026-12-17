"""Exceptions raised by the runtime."""

from __future__ import annotations


class AgentError(Exception):
    """Base class for every error this package raises."""


class ToolNotFound(AgentError):
    """The model asked for a tool that is not in the registry."""

    def __init__(self, name: str, available: tuple[str, ...] = ()) -> None:
        self.name = name
        self.available = available
        known = ", ".join(sorted(available)) or "none"
        super().__init__(f"no tool named {name!r} (known tools: {known})")


class ToolExecutionError(AgentError):
    """A tool raised while the runtime was calling it."""

    def __init__(self, name: str, cause: BaseException) -> None:
        self.name = name
        self.cause = cause
        super().__init__(f"tool {name!r} raised {type(cause).__name__}: {cause}")
