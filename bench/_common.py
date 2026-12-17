"""Shared helpers for the benchmarks."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_runtime import Message, ToolCall  # noqa: E402

_ids = itertools.count(1)


def tool_turn(name: str, **arguments) -> Message:
    return Message("assistant", "", (ToolCall(f"c{next(_ids)}", name, arguments),))


def answer(text: str = "done") -> Message:
    return Message("assistant", text)


def rule(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def row(label: str, *cells: object) -> None:
    print(f"  {label:<34}" + "".join(f"{str(c):>16}" for c in cells))
