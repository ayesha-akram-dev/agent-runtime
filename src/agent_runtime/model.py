"""Model clients.

The runtime never imports a provider SDK. It talks to this protocol, which
keeps the loop testable and lets a recorded run be replayed exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from agent_runtime.messages import Message, context_tokens, message_tokens


@dataclass(frozen=True)
class ModelResponse:
    """One assistant turn, with the tokens it cost."""

    message: Message
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@runtime_checkable
class ModelClient(Protocol):
    """Anything that can turn a context window into one assistant turn."""

    def complete(self, messages: Sequence[Message]) -> ModelResponse:  # pragma: no cover
        ...


Script = Iterable["Message | Callable[[Sequence[Message]], Message]"]


class ScriptedModel:
    """A deterministic model driven by a fixed script.

    Each entry is either a :class:`Message` or a callable that receives the
    context and returns one. Prompt tokens are measured from the context the
    loop actually sent, which is what makes the context-growth benchmark real
    rather than assumed.
    """

    __slots__ = ("_script", "_index", "_calls", "_contexts")

    def __init__(self, script: Script) -> None:
        self._script = list(script)
        if not self._script:
            raise ValueError("a scripted model needs at least one turn")
        self._index = 0
        self._calls = 0
        self._contexts: list[int] = []

    def complete(self, messages: Sequence[Message]) -> ModelResponse:
        entry = self._script[min(self._index, len(self._script) - 1)]
        self._index += 1
        self._calls += 1
        prompt = context_tokens(list(messages))
        self._contexts.append(prompt)
        message = entry(messages) if callable(entry) else entry
        return ModelResponse(
            message=message,
            prompt_tokens=prompt,
            completion_tokens=message_tokens(message),
        )

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def context_sizes(self) -> tuple[int, ...]:
        """Prompt tokens for every call, in order. The growth curve."""
        return tuple(self._contexts)

    @property
    def exhausted(self) -> bool:
        return self._index >= len(self._script)


class ReplayModel:
    """Replays the assistant turns recorded in a trace, in order.

    Pair it with the same tools and the same clock and a run reproduces
    exactly; feed it a trace from a different agent and it raises as soon as
    the script runs out.
    """

    __slots__ = ("_turns", "_index")

    def __init__(self, turns: Sequence[Message]) -> None:
        self._turns = list(turns)
        self._index = 0

    @classmethod
    def from_trace(cls, trace: object) -> ReplayModel:
        steps = getattr(trace, "steps", ())
        return cls([step.assistant for step in steps])

    def complete(self, messages: Sequence[Message]) -> ModelResponse:
        if self._index >= len(self._turns):
            raise IndexError(
                f"replay exhausted after {len(self._turns)} turns; "
                "the run diverged from the recorded trace"
            )
        message = self._turns[self._index]
        self._index += 1
        return ModelResponse(
            message=message,
            prompt_tokens=context_tokens(list(messages)),
            completion_tokens=message_tokens(message),
        )
