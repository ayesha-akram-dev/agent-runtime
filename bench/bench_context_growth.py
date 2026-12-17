"""How a transcript grows when every step appends a tool result.

Each step re-sends the whole transcript, so the prompt tokens a run spends
are the sum of a growing context: quadratic in the number of steps, not
linear. This measures the curve and what two mitigations do to it.
"""

from __future__ import annotations

from _common import answer, row, rule, tool_turn
from agent_runtime import Agent, Budget, FunctionTool, ScriptedModel

STEPS = 12
OUTPUT_CHARS = 2000


def measure(**kwargs) -> tuple[tuple[int, ...], int]:
    tool = FunctionTool("fetch", lambda page=0: "x" * OUTPUT_CHARS)
    script = [tool_turn("fetch", page=i) for i in range(STEPS)] + [answer()]
    model = ScriptedModel(script)
    trace = Agent(model, [tool], budget=Budget(max_steps=STEPS + 1), **kwargs).run("research")
    return model.context_sizes, trace.usage.prompt_tokens


def measure_n(steps: int) -> int:
    """Total prompt tokens for a run of ``steps`` steps, nothing elided."""
    tool = FunctionTool("fetch", lambda page=0: "x" * OUTPUT_CHARS)
    script = [tool_turn("fetch", page=i) for i in range(steps)] + [answer()]
    model = ScriptedModel(script)
    trace = Agent(model, [tool], budget=Budget(max_steps=steps + 1)).run("research")
    return trace.usage.prompt_tokens


def main() -> None:
    plain, plain_total = measure()
    windowed, windowed_total = measure(tool_output_window=2)
    clipped, clipped_total = measure(max_tool_output_chars=200)

    rule(f"Prompt tokens per step ({STEPS} steps, {OUTPUT_CHARS} chars per tool result)")
    row("step", "unbounded", "window=2", "clip=200")
    for i in range(0, len(plain), 2):
        row(str(i), plain[i], windowed[i], clipped[i])

    rule("Totals across the run")
    row("unbounded", plain_total)
    row("elide output older than 2 steps", windowed_total, f"{plain_total / windowed_total:.1f}x less")
    row("clip each result to 200 chars", clipped_total, f"{plain_total / clipped_total:.1f}x less")

    rule("The context is linear; the bill is quadratic")
    first, last = plain[1] - plain[0], plain[-1] - plain[-2]
    row("per-step increase, first vs last", first, last)
    for steps in (6, 12, 24, 48):
        total = measure_n(steps)
        row(f"{steps} steps, total prompt tokens", total)
    base = measure_n(6)
    row("48 steps / 6 steps", f"{measure_n(48) / base:.1f}x", "(8x the steps)")
    print()
    print("  Each step re-sends every step before it, so the context grows by a")
    print("  constant amount per step and the run's total grows with its square.")


if __name__ == "__main__":
    main()
