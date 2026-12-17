# agent-runtime

A ReAct loop that stops.

Most agent frameworks make the loop easy to start. The hard part is making it
end: on an answer, on a budget, on a deadline, or on the recognition that the
model is going in circles. This is a small, dependency-free runtime that
treats stopping as the feature.

```python
from agent_runtime import Agent, Budget, FunctionTool, ScriptedModel

search = FunctionTool("search", lambda q: lookup(q), "Search the docs.")

agent = Agent(
    model,                                  # anything with .complete(messages)
    [search],
    budget=Budget(max_steps=8, max_tokens=20_000, max_seconds=30),
    tool_output_window=2,                   # elide stale tool output
)

trace = agent.run("Which release dropped Python 3.8?")
print(trace.stop_reason, trace.usage.total_tokens)
```

Python 3.10+. No dependencies. No provider SDK: the runtime talks to a
`complete(messages) -> ModelResponse` protocol, so the same code runs against
a real API, a scripted fake in a test, or a recorded trace on replay.

---

## Three measurements

Every number below comes from a script in [`bench/`](bench/) that runs in CI
on each push. Time is simulated through `ManualClock`, so the results are
identical on every machine.

### 1. A model going in circles is expensive, and the step budget is a bad brake

`python bench/bench_loop_detection.py`

A model that alternates `search(x)`, `read(y)`, `search(x)`, `read(y)` never
makes progress. The step budget does eventually stop it - after paying for
every step on the way there.

|                     | stop reason     | steps | tool calls | tokens |
| ------------------- | --------------- | ----: | ---------: | -----: |
| loop detection off  | `step_limit`    |    30 |         30 | 94,800 |
| loop detection on   | `loop_detected` |     5 |          4 |  2,269 |

**41.8x fewer tokens**, and the run ends with a stop reason that says what
went wrong instead of one that says it ran out of room.

Detection keys on `(tool name, canonical arguments)`, so `{"a": 1, "b": 2}`
and `{"b": 2, "a": 1}` are the same call, call ids are ignored, and genuinely
different arguments are never mistaken for a loop. Patience is configurable:
`max_repeats=2` stops on the third identical call.

### 2. The context grows linearly; the bill grows with the square

`python bench/bench_context_growth.py`

Every step re-sends the whole transcript. With 2,000 characters of tool output
per step, the context grows by a flat 517 tokens each step - and the run's
total prompt spend grows quadratically, because each step pays for all the
steps before it.

| steps | total prompt tokens |
| ----: | ------------------: |
|     6 |              10,899 |
|    12 |              40,404 |
|    24 |             155,250 |
|    48 |             608,286 |

8x the steps, **55.8x the tokens**.

Two mitigations, measured over the same 12-step run:

| strategy                           | prompt tokens | vs unbounded |
| ---------------------------------- | ------------: | -----------: |
| unbounded                          |        40,404 |            - |
| elide tool output older than 2 steps |       8,263 |    4.9x less |
| clip each tool result to 200 chars |         6,084 |    6.6x less |

Elision rewrites only the context the model sees; the full output stays in the
trace, and the tool call itself stays visible, so the model can still see what
it has already tried.

### 3. A wall-clock deadline is a contract, not a guarantee

`python bench/bench_deadline.py`

The loop checks the clock between steps and the moment a tool returns. It
cannot preempt a tool that is already running - not without threads and a kill
switch that leaves the tool's state undefined.

Budget 1.0s, each tool call wanting 3.0s:

|                                 | elapsed | overshoot |
| ------------------------------- | ------: | --------: |
| tool ignores the deadline       |   3.00s |  **200%** over budget |
| tool reads `deadline_remaining` |   1.10s |   **10%** over budget |

**20x worse** overshoot from the blocking tool. A tool that declares a
`deadline_remaining` parameter is handed the seconds left and can stop itself;
a tool that does not is never passed an argument it did not ask for. The
runtime is honest about which of those two it is dealing with.

---

## What it does

**Budgets.** `max_steps`, `max_tokens` and `max_seconds`, each optional,
checked before the loop spends anything on a model call. Every run ends with
exactly one `StopReason`: `final_answer`, `step_limit`, `token_limit`,
`deadline`, `loop_detected`, `cancelled` or `tool_error`.

**Loop detection.** Signature-based, argument-order independent, off by a flag
if you want it off.

**Context control.** Clip a single oversized tool result, elide results that
have aged out of a window, or neither.

**Tool failure as data.** A tool that raises, or a tool the model invented,
becomes an error turn the model can read and recover from - not an exception
that kills the run. `stop_on_tool_error=True` if you would rather it stopped.

**Cancellation.** A thread-safe flag checked before each model call and after
each tool. A tool that declares `cancel` can poll it mid-call.

**Replayable traces.** Every run produces a `Trace` that serialises to JSON and
back. Feed it to `ReplayModel` with the same tools and the run reproduces step
for step; feed it a trace from a different agent and it raises as soon as the
recording and the run diverge.

**No hidden clock.** Every deadline is read through a `Clock`. Tests use
`ManualClock` and run in 0.12 seconds.

## Install

```bash
git clone https://github.com/ayesha-akram-dev/agent-runtime
cd agent-runtime
pip install -e ".[dev]"
pytest -q
```

## Tests

111 tests, run on Python 3.10, 3.11, 3.12 and 3.13 in CI.

```bash
pytest -q
ruff check .
python bench/bench_loop_detection.py
python bench/bench_context_growth.py
python bench/bench_deadline.py
```

## Two things the tests pinned down

`Usage.seconds` used to be rounded to six decimal places on the way into a
dict. A trace that is supposed to be replayable has to survive a JSON round
trip exactly, and a round-trip test is what caught it.

Loop detection runs *before* the tool does. The repeated call is recorded in
the trace so the transcript shows what the model asked for, but it is never
executed - which matters when the repeated call is a write.

## License

MIT
