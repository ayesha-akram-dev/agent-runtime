"""What an oscillating model costs, with and without loop detection.

A model that alternates between two tool calls never makes progress. Nothing
in the loop is broken when that happens: the step budget eventually stops it,
having paid for every step on the way. The question this measures is how much
of that budget a cheap signature check saves.
"""

from __future__ import annotations

from _common import answer, row, rule, tool_turn
from agent_runtime import Agent, Budget, FunctionTool, ScriptedModel, StopReason

STEP_BUDGET = 30
OUTPUT_CHARS = 800


def build_tools() -> list[FunctionTool]:
    return [
        FunctionTool("search", lambda q="": "r" * OUTPUT_CHARS),
        FunctionTool("read", lambda doc="": "d" * OUTPUT_CHARS),
    ]


def oscillating_script() -> list:
    """search(x), read(y), search(x), read(y), ... forever."""
    return [tool_turn("search", q="x"), tool_turn("read", doc="y")] * STEP_BUDGET


def run(detect: bool) -> tuple[StopReason, int, int, int]:
    model = ScriptedModel(oscillating_script() + [answer()])
    trace = Agent(
        model,
        build_tools(),
        budget=Budget(max_steps=STEP_BUDGET),
        detect_loops=detect,
        max_repeats=2,
    ).run("find the answer")
    return (
        trace.stop_reason,
        len(trace),
        trace.usage.tool_calls,
        trace.usage.total_tokens,
    )


def main() -> None:
    rule(f"Oscillating model, step budget {STEP_BUDGET}")
    row("", "stop reason", "steps", "tool calls", "tokens")
    off = run(detect=False)
    on = run(detect=True)
    row("loop detection off", off[0].value, off[1], off[2], off[3])
    row("loop detection on", on[0].value, on[1], on[2], on[3])

    rule("Saving")
    row("steps", f"{off[1]} -> {on[1]}", f"{off[1] / on[1]:.1f}x")
    row("tool calls", f"{off[2]} -> {on[2]}", f"{off[2] / on[2]:.1f}x")
    row("tokens", f"{off[3]} -> {on[3]}", f"{off[3] / on[3]:.1f}x")

    print()
    print(f"  A repeated (tool, arguments) pair is stopped on repeat {2 + 1}.")
    print("  Distinct arguments are never a loop; see tests/test_loop.py.")


if __name__ == "__main__":
    main()
