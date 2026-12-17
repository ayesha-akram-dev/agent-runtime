"""Tools, and the registry the loop dispatches through."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from agent_runtime.cancel import Cancellation
from agent_runtime.errors import ToolExecutionError, ToolNotFound


@dataclass(frozen=True)
class ToolResult:
    """What a tool handed back."""

    content: str
    is_error: bool = False

    def __len__(self) -> int:
        return len(self.content)


@runtime_checkable
class Tool(Protocol):
    """Anything the registry can dispatch to."""

    name: str
    description: str

    def invoke(self, arguments: dict[str, Any], **context: Any) -> ToolResult:  # pragma: no cover
        ...


class FunctionTool:
    """Wraps a plain callable as a tool.

    Two keyword arguments are injected only if the callable declares them, so
    an ordinary function stays an ordinary function:

    ``deadline_remaining``
        Seconds left in the run's wall-clock budget, or ``None`` when the run
        is not time-bounded. A long-running tool should honour it; the runtime
        cannot preempt a call that has already started.
    ``cancel``
        The run's :class:`~agent_runtime.cancel.Cancellation` flag.
    """

    __slots__ = ("name", "description", "_fn", "_wants")

    def __init__(self, name: str, fn: Callable[..., Any], description: str = "") -> None:
        if not name:
            raise ValueError("a tool needs a name")
        self.name = name
        self.description = description or (inspect.getdoc(fn) or "").strip()
        self._fn = fn
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):  # builtins without signatures
            params = {}
        self._wants = {
            key for key in ("deadline_remaining", "cancel") if key in params
        }

    def invoke(self, arguments: dict[str, Any], **context: Any) -> ToolResult:
        kwargs = dict(arguments)
        for key in self._wants:
            kwargs[key] = context.get(key)
        try:
            raw = self._fn(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surfaced to the model as an error turn
            raise ToolExecutionError(self.name, exc) from exc
        if isinstance(raw, ToolResult):
            return raw
        return ToolResult(content="" if raw is None else str(raw))

    def __repr__(self) -> str:
        return f"FunctionTool({self.name!r})"


class ToolRegistry:
    """Name to tool, with a clear error when the model invents one."""

    __slots__ = ("_tools",)

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFound(name, tuple(self._tools)) from None

    def invoke(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        deadline_remaining: float | None = None,
        cancel: Cancellation | None = None,
    ) -> ToolResult:
        return self.get(name).invoke(
            arguments, deadline_remaining=deadline_remaining, cancel=cancel
        )

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools
