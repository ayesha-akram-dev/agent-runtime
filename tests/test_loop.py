from __future__ import annotations

import pytest

from agent_runtime import (
    Agent,
    Budget,
    Cancellation,
    FunctionTool,
    ManualClock,
    ScriptedModel,
    StopReason,
)
from agent_runtime.loop import run_agent
from conftest import answer, multi_tool_turn, tool_turn


def test_an_immediate_answer_ends_in_one_step(echo_tool):
    trace = Agent(ScriptedModel([answer("42")]), [echo_tool]).run("what is six by seven")
    assert trace.stop_reason is StopReason.FINAL_ANSWER
    assert trace.final_text == "42"
    assert len(trace) == 1
    assert trace.succeeded


def test_a_tool_call_is_executed_and_fed_back(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="hi"), answer("said hi")])
    trace = Agent(model, [echo_tool]).run("say hi")
    assert trace.stop_reason is StopReason.FINAL_ANSWER
    assert len(trace) == 2
    assert trace.steps[0].tool_results[0].content == "echo:hi"


def test_tool_results_reach_the_next_context(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="hi"), answer("ok")])
    Agent(model, [echo_tool]).run("go")
    # The second call's context is bigger: it carries the assistant turn and
    # the tool result the first call produced.
    assert model.context_sizes[1] > model.context_sizes[0]


def test_several_tools_in_one_turn_all_run(echo_tool, adder_tool):
    model = ScriptedModel(
        [multi_tool_turn(("echo", {"text": "a"}), ("add", {"a": 1, "b": 2})), answer("ok")]
    )
    trace = Agent(model, [echo_tool, adder_tool]).run("both")
    assert [m.content for m in trace.steps[0].tool_results] == ["echo:a", "3"]
    assert trace.usage.tool_calls == 2


def test_the_system_prompt_leads_the_context(echo_tool):
    model = ScriptedModel([answer("ok")])
    trace = Agent(model, [echo_tool], system_prompt="You are terse.").run("hi")
    assert trace.messages[0].role == "system"
    assert trace.messages[0].content == "You are terse."


def test_no_system_message_when_none_is_given(echo_tool):
    trace = Agent(ScriptedModel([answer("ok")]), [echo_tool]).run("hi")
    assert trace.messages[0].role == "user"


def test_the_step_budget_stops_a_model_that_never_answers(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="again")])
    trace = Agent(model, [echo_tool], budget=Budget(max_steps=4), detect_loops=False).run("go")
    assert trace.stop_reason is StopReason.STEP_LIMIT
    assert len(trace) == 4
    assert trace.usage.steps == 4


def test_the_token_budget_stops_the_run(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="x" * 400)])
    trace = Agent(
        model,
        [echo_tool],
        budget=Budget(max_steps=50, max_tokens=300),
        detect_loops=False,
    ).run("go")
    assert trace.stop_reason is StopReason.TOKEN_LIMIT
    assert trace.usage.total_tokens >= 300


def test_the_deadline_stops_the_run_between_steps(echo_tool):
    clock = ManualClock()
    slow = FunctionTool("slow", lambda: clock.sleep(0.4) or "done")
    model = ScriptedModel([tool_turn("slow")])
    trace = Agent(
        model,
        [slow],
        budget=Budget(max_steps=50, max_seconds=1.0),
        clock=clock,
        detect_loops=False,
    ).run("go")
    assert trace.stop_reason is StopReason.DEADLINE
    assert clock.now() >= 1.0


def test_a_cancelled_run_stops_before_the_next_model_call(echo_tool):
    flag = Cancellation()
    flag.cancel()
    trace = Agent(ScriptedModel([answer("never")]), [echo_tool]).run("go", cancel=flag)
    assert trace.stop_reason is StopReason.CANCELLED
    assert len(trace) == 0


def test_cancelling_inside_a_tool_stops_after_it_returns():
    flag = Cancellation()
    model = ScriptedModel([tool_turn("stopper"), answer("never")])
    stopper = FunctionTool("stopper", lambda: flag.cancel() or "stopping")
    trace = Agent(model, [stopper]).run("go", cancel=flag)
    assert trace.stop_reason is StopReason.CANCELLED
    assert len(trace) == 1


def test_a_failing_tool_becomes_an_error_turn_by_default(exploding_tool):
    model = ScriptedModel([tool_turn("boom"), answer("recovered")])
    trace = Agent(model, [exploding_tool]).run("go")
    assert trace.stop_reason is StopReason.FINAL_ANSWER
    assert trace.steps[0].tool_results[0].is_error
    assert "blew up" in trace.steps[0].tool_results[0].content
    assert trace.usage.tool_errors == 1


def test_a_failing_tool_can_stop_the_run(exploding_tool):
    model = ScriptedModel([tool_turn("boom"), answer("never")])
    trace = Agent(model, [exploding_tool], stop_on_tool_error=True).run("go")
    assert trace.stop_reason is StopReason.TOOL_ERROR
    assert len(trace) == 1


def test_an_invented_tool_is_reported_to_the_model_not_raised(echo_tool):
    model = ScriptedModel([tool_turn("teleport"), answer("ok")])
    trace = Agent(model, [echo_tool]).run("go")
    result = trace.steps[0].tool_results[0]
    assert result.is_error
    assert "teleport" in result.content
    assert trace.stop_reason is StopReason.FINAL_ANSWER


def test_repeating_one_call_trips_loop_detection(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="same")])
    # The scripted model repeats its last turn forever, but the ids differ;
    # detection keys on name plus arguments, not on the call id.
    trace = Agent(model, [echo_tool], budget=Budget(max_steps=20), max_repeats=2).run("go")
    assert trace.stop_reason is StopReason.LOOP_DETECTED
    assert len(trace) == 3


def test_max_repeats_controls_how_much_patience_there_is(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="same")])
    trace = Agent(model, [echo_tool], budget=Budget(max_steps=20), max_repeats=5).run("go")
    assert trace.stop_reason is StopReason.LOOP_DETECTED
    assert len(trace) == 6


def test_loop_detection_can_be_switched_off(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="same")])
    trace = Agent(
        model, [echo_tool], budget=Budget(max_steps=5), detect_loops=False
    ).run("go")
    assert trace.stop_reason is StopReason.STEP_LIMIT


def test_different_arguments_are_not_a_loop(adder_tool):
    turns = [tool_turn("add", a=i, b=1) for i in range(5)] + [answer("ok")]
    trace = Agent(ScriptedModel(turns), [adder_tool], budget=Budget(max_steps=10)).run("go")
    assert trace.stop_reason is StopReason.FINAL_ANSWER


def test_argument_order_does_not_hide_a_loop(adder_tool):
    turns = [
        tool_turn("add", a=1, b=2),
        tool_turn("add", b=2, a=1),
        tool_turn("add", a=1, b=2),
        answer("ok"),
    ]
    trace = Agent(ScriptedModel(turns), [adder_tool], budget=Budget(max_steps=10)).run("go")
    assert trace.stop_reason is StopReason.LOOP_DETECTED


def test_an_alternating_two_call_cycle_is_caught(echo_tool, adder_tool):
    turns = [
        tool_turn("echo", text="a"),
        tool_turn("add", a=1, b=1),
    ] * 4
    trace = Agent(
        ScriptedModel(turns), [echo_tool, adder_tool], budget=Budget(max_steps=20)
    ).run("go")
    assert trace.stop_reason is StopReason.LOOP_DETECTED
    assert len(trace) == 5


def test_long_tool_output_is_truncated_with_a_marker():
    big = FunctionTool("big", lambda: "x" * 5000)
    model = ScriptedModel([tool_turn("big"), answer("ok")])
    trace = Agent(model, [big], max_tool_output_chars=100).run("go")
    content = trace.steps[0].tool_results[0].content
    assert content.startswith("x" * 100)
    assert "truncated: 4900 of 5000" in content


def test_short_output_is_left_alone(echo_tool):
    model = ScriptedModel([tool_turn("echo", text="hi"), answer("ok")])
    trace = Agent(model, [echo_tool], max_tool_output_chars=100).run("go")
    assert trace.steps[0].tool_results[0].content == "echo:hi"


def test_the_elision_window_shrinks_the_context_not_the_trace():
    big = FunctionTool("big", lambda n=0: "x" * 4000)
    turns = [tool_turn("big", n=i) for i in range(6)] + [answer("ok")]
    windowed = ScriptedModel(turns)
    Agent(windowed, [big], budget=Budget(max_steps=10), tool_output_window=2).run("go")
    unwindowed = ScriptedModel([tool_turn("big", n=i) for i in range(6)] + [answer("ok")])
    trace = Agent(unwindowed, [big], budget=Budget(max_steps=10)).run("go")
    assert windowed.context_sizes[-1] < unwindowed.context_sizes[-1]
    # The full output is still recorded in the trace.
    assert len(trace.steps[0].tool_results[0].content) == 4000


def test_elided_output_keeps_the_call_visible():
    big = FunctionTool("big", lambda n=0: "x" * 4000)
    seen = []

    def spy(messages):
        seen.append([m.content for m in messages if m.role == "tool"])
        return answer("ok")

    turns = [tool_turn("big", n=0), tool_turn("big", n=1), spy]
    Agent(ScriptedModel(turns), [big], budget=Budget(max_steps=5), tool_output_window=1).run("go")
    assert any("elided" in c for c in seen[-1])


@pytest.mark.parametrize("bad", [0, -3])
def test_max_repeats_must_be_positive(bad, echo_tool):
    with pytest.raises(ValueError, match="max_repeats"):
        Agent(ScriptedModel([answer()]), [echo_tool], max_repeats=bad)


def test_truncation_limit_must_be_positive(echo_tool):
    with pytest.raises(ValueError, match="max_tool_output_chars"):
        Agent(ScriptedModel([answer()]), [echo_tool], max_tool_output_chars=0)


def test_window_must_be_positive(echo_tool):
    with pytest.raises(ValueError, match="tool_output_window"):
        Agent(ScriptedModel([answer()]), [echo_tool], tool_output_window=0)


def test_run_agent_is_a_one_shot_wrapper(echo_tool):
    trace = run_agent(ScriptedModel([answer("hi")]), [echo_tool], prompt="go")
    assert trace.final_text == "hi"


def test_usage_records_elapsed_time(echo_tool):
    clock = ManualClock()
    ticking = FunctionTool("tick", lambda: clock.sleep(0.25) or "tock")
    model = ScriptedModel([tool_turn("tick"), answer("ok")])
    trace = Agent(model, [ticking], clock=clock).run("go")
    assert trace.usage.seconds == pytest.approx(0.25)
