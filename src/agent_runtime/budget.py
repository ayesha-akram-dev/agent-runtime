"""Budgets, usage accounting and the reasons a run can end."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class StopReason(str, Enum):
    """Why the loop stopped. Every run ends with exactly one of these."""

    FINAL_ANSWER = "final_answer"
    STEP_LIMIT = "step_limit"
    TOKEN_LIMIT = "token_limit"
    DEADLINE = "deadline"
    LOOP_DETECTED = "loop_detected"
    CANCELLED = "cancelled"
    TOOL_ERROR = "tool_error"

    @property
    def is_success(self) -> bool:
        return self is StopReason.FINAL_ANSWER

    @property
    def is_exhaustion(self) -> bool:
        """True when the run hit a ceiling rather than finishing or failing."""
        return self in (
            StopReason.STEP_LIMIT,
            StopReason.TOKEN_LIMIT,
            StopReason.DEADLINE,
        )


@dataclass(frozen=True)
class Budget:
    """The ceilings on a single run.

    ``max_seconds`` is wall-clock time measured from the first model call. It
    is checked between steps and immediately after each tool returns, so a
    blocking tool can overshoot it; see ``FunctionTool`` for the cooperative
    path that does not.
    """

    max_steps: int = 10
    max_tokens: int | None = None
    max_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be positive when set")
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive when set")

    def with_steps(self, max_steps: int) -> Budget:
        return replace(self, max_steps=max_steps)


@dataclass
class Usage:
    """Running totals for one run."""

    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add_model_call(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    def to_dict(self) -> dict[str, float | int]:
        return {
            "steps": self.steps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "seconds": self.seconds,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, float | int]) -> Usage:
        return cls(
            steps=int(raw.get("steps", 0)),
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            tool_calls=int(raw.get("tool_calls", 0)),
            tool_errors=int(raw.get("tool_errors", 0)),
            seconds=float(raw.get("seconds", 0.0)),
        )
