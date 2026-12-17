"""The agent loop itself."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from agent_runtime.budget import Budget, StopReason, Usage
from agent_runtime.cancel import Cancellation
from agent_runtime.clock import Clock, SystemClock
from agent_runtime.errors import ToolExecutionError, ToolNotFound
from agent_runtime.messages import Message, ToolCall
from agent_runtime.model import ModelClient
from agent_runtime.tools import Tool, ToolRegistry, ToolResult
from agent_runtime.trace import Step, Trace

#: Replaces the body of a tool result that has aged out of the window.
ELIDED = "[elided: {chars} characters of tool output from step {step}]"

#: Appended when a single tool result is longer than max_tool_output_chars.
TRUNCATED = "\n[truncated: {dropped} of {total} characters]"


class Agent:
    """A ReAct loop with a budget, loop detection and a replayable trace.

    The loop is deliberately boring: call the model, run whatever tools it
    asked for, append the results, repeat until it answers or a ceiling is
    hit. Everything interesting is in what it refuses to do - run forever,
    spend an unbounded number of tokens, or re-send a tool result that
    stopped being useful ten steps ago.
    """

    def __init__(
        self,
        model: ModelClient,
        tools: Iterable[Tool] = (),
        *,
        budget: Budget | None = None,
        clock: Clock | None = None,
        system_prompt: str = "",
        detect_loops: bool = True,
        max_repeats: int = 2,
        max_tool_output_chars: int | None = None,
        tool_output_window: int | None = None,
        stop_on_tool_error: bool = False,
    ) -> None:
        if max_repeats < 1:
            raise ValueError("max_repeats must be at least 1")
        if max_tool_output_chars is not None and max_tool_output_chars < 1:
            raise ValueError("max_tool_output_chars must be positive when set")
        if tool_output_window is not None and tool_output_window < 1:
            raise ValueError("tool_output_window must be positive when set")
        self.model = model
        self.registry = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
        self.budget = budget or Budget()
        self.clock: Clock = clock or SystemClock()
        self.system_prompt = system_prompt
        self.detect_loops = detect_loops
        self.max_repeats = max_repeats
        self.max_tool_output_chars = max_tool_output_chars
        self.tool_output_window = tool_output_window
        self.stop_on_tool_error = stop_on_tool_error

    # ---------------------------------------------------------------- public

    def run(self, prompt: str, *, cancel: Cancellation | None = None) -> Trace:
        """Run until the model answers or a ceiling stops it."""
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message("system", self.system_prompt))
        messages.append(Message("user", prompt))

        trace = Trace(steps=[], stop_reason=StopReason.STEP_LIMIT)
        usage = trace.usage = Usage()
        seen: Counter[tuple[str, str]] = Counter()
        started = self.clock.now()
        # Which step produced each tool message, for the elision window.
        produced_at: dict[int, int] = {}

        while True:
            stop = self._precheck(usage, started, cancel)
            if stop is not None:
                trace.stop_reason = stop
                break

            step_index = len(trace.steps)
            step_started = self.clock.now()
            view = self._context(messages, produced_at, step_index)
            response = self.model.complete(view)
            usage.add_model_call(response.prompt_tokens, response.completion_tokens)
            assistant = response.message
            messages.append(assistant)

            if not assistant.wants_tools:
                trace.final_text = assistant.content
                trace.stop_reason = StopReason.FINAL_ANSWER
                trace.steps.append(
                    Step(
                        index=step_index,
                        assistant=assistant,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        started_at=step_started,
                        ended_at=self.clock.now(),
                    )
                )
                usage.steps = len(trace.steps)
                break

            results, stop = self._run_tools(
                assistant.tool_calls, seen, usage, started, cancel
            )
            for message in results:
                produced_at[id(message)] = step_index
                messages.append(message)

            trace.steps.append(
                Step(
                    index=step_index,
                    assistant=assistant,
                    tool_results=tuple(results),
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    started_at=step_started,
                    ended_at=self.clock.now(),
                )
            )
            usage.steps = len(trace.steps)

            if stop is not None:
                trace.stop_reason = stop
                break

        usage.steps = len(trace.steps)
        usage.seconds = self.clock.now() - started
        trace.messages = messages
        return trace

    # --------------------------------------------------------------- private

    def _precheck(
        self, usage: Usage, started: float, cancel: Cancellation | None
    ) -> StopReason | None:
        """The ceilings, checked before spending anything on a model call."""
        if cancel is not None and cancel.is_set():
            return StopReason.CANCELLED
        if usage.steps >= self.budget.max_steps:
            return StopReason.STEP_LIMIT
        if (
            self.budget.max_tokens is not None
            and usage.total_tokens >= self.budget.max_tokens
        ):
            return StopReason.TOKEN_LIMIT
        if self._out_of_time(started):
            return StopReason.DEADLINE
        return None

    def _out_of_time(self, started: float) -> bool:
        if self.budget.max_seconds is None:
            return False
        return (self.clock.now() - started) >= self.budget.max_seconds

    def _remaining(self, started: float) -> float | None:
        if self.budget.max_seconds is None:
            return None
        return self.budget.max_seconds - (self.clock.now() - started)

    def _run_tools(
        self,
        calls: Sequence[ToolCall],
        seen: Counter[tuple[str, str]],
        usage: Usage,
        started: float,
        cancel: Cancellation | None,
    ) -> tuple[list[Message], StopReason | None]:
        results: list[Message] = []
        for call in calls:
            signature = call.signature()
            seen[signature] += 1
            if self.detect_loops and seen[signature] > self.max_repeats:
                return results, StopReason.LOOP_DETECTED

            usage.tool_calls += 1
            result = self._invoke(call, started, cancel)
            if result.is_error:
                usage.tool_errors += 1
            results.append(
                Message(
                    "tool",
                    self._clip(result.content),
                    tool_call_id=call.id,
                    is_error=result.is_error,
                )
            )
            if result.is_error and self.stop_on_tool_error:
                return results, StopReason.TOOL_ERROR
            if cancel is not None and cancel.is_set():
                return results, StopReason.CANCELLED
            if self._out_of_time(started):
                return results, StopReason.DEADLINE
        return results, None

    def _invoke(
        self, call: ToolCall, started: float, cancel: Cancellation | None
    ) -> ToolResult:
        """Run one tool, turning failure into an error turn the model can read."""
        try:
            return self.registry.invoke(
                call.name,
                call.arguments,
                deadline_remaining=self._remaining(started),
                cancel=cancel,
            )
        except ToolNotFound as exc:
            return ToolResult(content=str(exc), is_error=True)
        except ToolExecutionError as exc:
            return ToolResult(content=str(exc), is_error=True)

    def _clip(self, content: str) -> str:
        limit = self.max_tool_output_chars
        if limit is None or len(content) <= limit:
            return content
        dropped = len(content) - limit
        return content[:limit] + TRUNCATED.format(dropped=dropped, total=len(content))

    def _context(
        self,
        messages: list[Message],
        produced_at: dict[int, int],
        step_index: int,
    ) -> list[Message]:
        """The window actually sent to the model.

        With ``tool_output_window`` set, tool results older than that many
        steps are replaced by a one-line placeholder. The call still appears
        in the transcript, so the model can see what it already tried; only
        the bulk is gone.
        """
        window = self.tool_output_window
        if window is None:
            return messages
        out: list[Message] = []
        for message in messages:
            origin = produced_at.get(id(message))
            if (
                message.role == "tool"
                and origin is not None
                and step_index - origin >= window
                and message.content
            ):
                out.append(
                    Message(
                        "tool",
                        ELIDED.format(chars=len(message.content), step=origin),
                        tool_call_id=message.tool_call_id,
                        is_error=message.is_error,
                    )
                )
            else:
                out.append(message)
        return out


def run_agent(
    model: ModelClient,
    tools: Iterable[Tool] = (),
    *,
    prompt: str,
    **kwargs: Any,
) -> Trace:
    """Convenience wrapper: build an agent, run it once, return the trace."""
    return Agent(model, tools, **kwargs).run(prompt)
