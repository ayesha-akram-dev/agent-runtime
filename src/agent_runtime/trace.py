"""The record a run leaves behind."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent_runtime.budget import StopReason, Usage
from agent_runtime.messages import Message


@dataclass(frozen=True)
class Step:
    """One pass through the loop: a model call and the tools it triggered."""

    index: int
    assistant: Message
    tool_results: tuple[Message, ...] = ()
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started_at: float = 0.0
    ended_at: float = 0.0

    @property
    def seconds(self) -> float:
        return self.ended_at - self.started_at

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(call.name for call in self.assistant.tool_calls)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "assistant": self.assistant.to_dict(),
            "tool_results": [m.to_dict() for m in self.tool_results],
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Step:
        return cls(
            index=int(raw["index"]),
            assistant=Message.from_dict(raw["assistant"]),
            tool_results=tuple(Message.from_dict(m) for m in raw.get("tool_results", ())),
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            started_at=float(raw.get("started_at", 0.0)),
            ended_at=float(raw.get("ended_at", 0.0)),
        )


@dataclass
class Trace:
    """Everything that happened, in order, plus why it stopped."""

    steps: list[Step] = field(default_factory=list)
    stop_reason: StopReason = StopReason.FINAL_ANSWER
    final_text: str = ""
    usage: Usage = field(default_factory=Usage)
    messages: list[Message] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    @property
    def succeeded(self) -> bool:
        return self.stop_reason.is_success

    @property
    def tool_sequence(self) -> tuple[str, ...]:
        """Every tool name the model asked for, flattened, in order."""
        return tuple(name for step in self.steps for name in step.tool_names)

    def assistant_turns(self) -> tuple[Message, ...]:
        return tuple(step.assistant for step in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "stop_reason": self.stop_reason.value,
            "final_text": self.final_text,
            "usage": self.usage.to_dict(),
            "messages": [m.to_dict() for m in self.messages],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Trace:
        return cls(
            steps=[Step.from_dict(s) for s in raw.get("steps", ())],
            stop_reason=StopReason(raw.get("stop_reason", "final_answer")),
            final_text=raw.get("final_text", ""),
            usage=Usage.from_dict(raw.get("usage", {})),
            messages=[Message.from_dict(m) for m in raw.get("messages", ())],
        )

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Trace:
        return cls.from_dict(json.loads(text))
