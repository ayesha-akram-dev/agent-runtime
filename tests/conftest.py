"""Shared fixtures and builders."""

from __future__ import annotations

import itertools

import pytest

from agent_runtime import FunctionTool, ManualClock, Message, ToolCall

_ids = itertools.count(1)


def tool_turn(name: str, **arguments) -> Message:
    """An assistant turn that asks for exactly one tool."""
    return Message("assistant", "", (ToolCall(f"call-{next(_ids)}", name, arguments),))


def multi_tool_turn(*calls: tuple[str, dict]) -> Message:
    """An assistant turn that asks for several tools at once."""
    return Message(
        "assistant",
        "",
        tuple(ToolCall(f"call-{next(_ids)}", name, args) for name, args in calls),
    )


def answer(text: str = "done") -> Message:
    """An assistant turn with no tool calls, which ends the run."""
    return Message("assistant", text)


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def echo_tool() -> FunctionTool:
    return FunctionTool("echo", lambda text="": f"echo:{text}", "Echo the input back.")


@pytest.fixture
def adder_tool() -> FunctionTool:
    return FunctionTool("add", lambda a=0, b=0: str(a + b), "Add two numbers.")


@pytest.fixture
def exploding_tool() -> FunctionTool:
    def boom(**_kwargs):
        raise RuntimeError("tool blew up")

    return FunctionTool("boom", boom, "Always raises.")
