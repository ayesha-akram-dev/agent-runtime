"""The message types the loop passes between the model and the tools."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]

#: Characters per token. Crude, but stable, which is what a budget needs.
CHARS_PER_TOKEN = 4

#: Per-message framing overhead, in tokens.
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_tokens(text: str) -> int:
    """Return a deterministic token estimate for ``text``.

    This is not a tokenizer. It is a monotonic, dependency-free approximation
    whose only job is to make budgets reproducible across machines.
    """
    if not text:
        return 0
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def canonical_args(arguments: dict[str, Any]) -> str:
    """Serialise tool arguments so that two equal calls compare equal."""
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class ToolCall:
    """A request from the model to run one tool."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def signature(self) -> tuple[str, str]:
        """A hashable identity for loop detection: name plus canonical args."""
        return (self.name, canonical_args(self.arguments))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolCall:
        return cls(id=raw["id"], name=raw["name"], arguments=dict(raw.get("arguments", {})))


@dataclass(frozen=True)
class Message:
    """One turn in the conversation."""

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    is_error: bool = False

    def __post_init__(self) -> None:
        if self.role == "tool" and self.tool_call_id is None:
            raise ValueError("a tool message must carry the tool_call_id it answers")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only an assistant message may carry tool calls")

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        if self.is_error:
            out["is_error"] = True
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Message:
        return cls(
            role=raw["role"],
            content=raw.get("content", ""),
            tool_calls=tuple(ToolCall.from_dict(t) for t in raw.get("tool_calls", ())),
            tool_call_id=raw.get("tool_call_id"),
            is_error=bool(raw.get("is_error", False)),
        )


def message_tokens(message: Message) -> int:
    """Estimate the token cost of one message, framing included."""
    total = estimate_tokens(message.content) + MESSAGE_OVERHEAD_TOKENS
    for call in message.tool_calls:
        total += estimate_tokens(call.name)
        total += estimate_tokens(canonical_args(call.arguments))
        total += MESSAGE_OVERHEAD_TOKENS
    return total


def context_tokens(messages: list[Message] | tuple[Message, ...]) -> int:
    """Estimate the token cost of a whole context window."""
    return sum(message_tokens(m) for m in messages)
