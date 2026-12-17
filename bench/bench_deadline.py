"""What a deadline is actually worth when a tool is already running.

The loop checks the clock between steps and after every tool returns. It
cannot preempt a tool that is mid-call - no in-process runtime can, short of
threads and a kill switch that leaves the tool's state undefined. So a
wall-clock budget is only as tight as the tools choose to make it.

The runtime's answer is cooperative: a tool that declares a
``deadline_remaining`` parameter is handed the seconds left and can stop
itself. This measures the difference that makes.

Time here is simulated through ManualClock, so the numbers are exact and
identical on every machine.
"""

from __future__ import annotations

from _common import answer, row, rule, tool_turn
from agent_runtime import Agent, Budget, FunctionTool, ManualClock, ScriptedModel

BUDGET_SECONDS = 1.0
WORK_SECONDS = 3.0
CHUNK_SECONDS = 0.1
STEPS = 4


def run(cooperative: bool) -> tuple[float, int, str]:
    clock = ManualClock()

    def blocking(page=0):
        """Works for WORK_SECONDS no matter what the budget says."""
        clock.sleep(WORK_SECONDS)
        return "fetched"

    def polite(page=0, deadline_remaining=None):
        """Works in chunks and stops when the run is out of time."""
        done = 0.0
        while done < WORK_SECONDS:
            if deadline_remaining is not None and done >= deadline_remaining:
                return f"stopped early after {done:.1f}s"
            clock.sleep(CHUNK_SECONDS)
            done += CHUNK_SECONDS
        return "fetched"

    tool = FunctionTool("fetch", polite if cooperative else blocking)
    script = [tool_turn("fetch", page=i) for i in range(STEPS)] + [answer()]
    trace = Agent(
        ScriptedModel(script),
        [tool],
        budget=Budget(max_steps=STEPS + 1, max_seconds=BUDGET_SECONDS),
        clock=clock,
    ).run("fetch everything")
    return trace.usage.seconds, len(trace), trace.stop_reason.value


def main() -> None:
    rule(f"Budget {BUDGET_SECONDS:.1f}s, each tool call wants {WORK_SECONDS:.1f}s")
    row("", "elapsed", "overshoot", "steps", "stop reason")

    blocking_s, blocking_steps, blocking_stop = run(cooperative=False)
    polite_s, polite_steps, polite_stop = run(cooperative=True)

    row(
        "tool ignores the deadline",
        f"{blocking_s:.2f}s",
        f"+{blocking_s - BUDGET_SECONDS:.2f}s",
        blocking_steps,
        blocking_stop,
    )
    row(
        "tool reads deadline_remaining",
        f"{polite_s:.2f}s",
        f"+{polite_s - BUDGET_SECONDS:.2f}s",
        polite_steps,
        polite_stop,
    )

    rule("Overshoot")
    over_blocking = blocking_s - BUDGET_SECONDS
    over_polite = polite_s - BUDGET_SECONDS
    row("blocking tool", f"{over_blocking / BUDGET_SECONDS * 100:.0f}% over budget")
    row("cooperative tool", f"{over_polite / BUDGET_SECONDS * 100:.0f}% over budget")
    if over_polite > 0:
        row("ratio", f"{over_blocking / over_polite:.1f}x worse")

    print()
    print("  A deadline is a contract between the loop and its tools, not a")
    print("  guarantee the loop can enforce on its own.")


if __name__ == "__main__":
    main()
