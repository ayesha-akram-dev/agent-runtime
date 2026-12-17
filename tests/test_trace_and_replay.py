from __future__ import annotations

import pytest

from agent_runtime import (
    Agent,
    Budget,
    FunctionTool,
    ManualClock,
    Message,
    ReplayModel,
    ScriptedModel,
    StopReason,
    Trace,
)
from conftest import answer, multi_tool_turn, tool_turn


def build_trace(**kwargs) -> Trace:
    model = ScriptedModel(
        [
            tool_turn("echo", text="one"),
            multi_tool_turn(("echo", {"text": "two"}), ("add", {"a": 1, "b": 2})),
            answer("finished"),
        ]
    )
    tools = [
        FunctionTool("echo", lambda text="": f"echo:{text}"),
        FunctionTool("add", lambda a=0, b=0: str(a + b)),
    ]
    return Agent(model, tools, budget=Budget(max_steps=10), **kwargs).run("go")


def test_trace_length_is_the_step_count():
    assert len(build_trace()) == 3


def test_a_trace_iterates_over_its_steps():
    trace = build_trace()
    assert [step.index for step in trace] == [0, 1, 2]


def test_tool_sequence_flattens_every_call():
    assert build_trace().tool_sequence == ("echo", "echo", "add")


def test_assistant_turns_are_recoverable():
    turns = build_trace().assistant_turns()
    assert len(turns) == 3
    assert turns[-1].content == "finished"


def test_step_duration_comes_from_the_clock():
    clock = ManualClock()
    tick = FunctionTool("tick", lambda: clock.sleep(0.5) or "t")
    model = ScriptedModel([tool_turn("tick"), answer("ok")])
    trace = Agent(model, [tick], clock=clock).run("go")
    assert trace.steps[0].seconds == pytest.approx(0.5)


def test_step_totals_add_prompt_and_completion():
    step = build_trace().steps[0]
    assert step.total_tokens == step.prompt_tokens + step.completion_tokens


def test_step_tool_names_read_off_the_assistant_turn():
    assert build_trace().steps[1].tool_names == ("echo", "add")


def test_a_trace_round_trips_through_json():
    original = build_trace()
    restored = Trace.from_json(original.to_json())
    assert restored.stop_reason is original.stop_reason
    assert restored.final_text == original.final_text
    assert restored.tool_sequence == original.tool_sequence
    assert restored.usage == original.usage


def test_json_is_stable_for_the_same_run():
    trace = build_trace()
    assert trace.to_json() == trace.to_json()


def test_round_tripping_twice_is_a_fixed_point():
    once = Trace.from_json(build_trace().to_json())
    twice = Trace.from_json(once.to_json())
    assert once.to_json() == twice.to_json()


def test_pretty_json_parses_too():
    restored = Trace.from_json(build_trace().to_json(indent=2))
    assert restored.succeeded


def test_a_failed_run_round_trips_its_stop_reason():
    model = ScriptedModel([tool_turn("echo", text="same")])
    tools = [FunctionTool("echo", lambda text="": text)]
    trace = Agent(model, tools, budget=Budget(max_steps=10)).run("go")
    assert Trace.from_json(trace.to_json()).stop_reason is StopReason.LOOP_DETECTED


def test_replay_reproduces_the_assistant_turns():
    original = build_trace()
    tools = [
        FunctionTool("echo", lambda text="": f"echo:{text}"),
        FunctionTool("add", lambda a=0, b=0: str(a + b)),
    ]
    replayed = Agent(ReplayModel.from_trace(original), tools, budget=Budget(max_steps=10)).run("go")
    assert replayed.tool_sequence == original.tool_sequence
    assert replayed.final_text == original.final_text
    assert replayed.stop_reason is original.stop_reason


def test_replay_reproduces_the_tool_results():
    original = build_trace()
    tools = [
        FunctionTool("echo", lambda text="": f"echo:{text}"),
        FunctionTool("add", lambda a=0, b=0: str(a + b)),
    ]
    replayed = Agent(ReplayModel.from_trace(original), tools, budget=Budget(max_steps=10)).run("go")
    for before, after in zip(original.steps, replayed.steps, strict=True):
        assert [m.content for m in before.tool_results] == [m.content for m in after.tool_results]


def test_replay_survives_a_json_round_trip():
    original = Trace.from_json(build_trace().to_json())
    tools = [
        FunctionTool("echo", lambda text="": f"echo:{text}"),
        FunctionTool("add", lambda a=0, b=0: str(a + b)),
    ]
    replayed = Agent(ReplayModel.from_trace(original), tools, budget=Budget(max_steps=10)).run("go")
    assert replayed.final_text == "finished"


def test_replay_raises_once_the_recording_runs_out():
    model = ReplayModel([Message("assistant", "", (tool_turn("echo", text="x").tool_calls[0],))])
    tools = [FunctionTool("echo", lambda text="": f"echo:{text}")]
    with pytest.raises(IndexError, match="diverged"):
        Agent(model, tools, budget=Budget(max_steps=5)).run("go")


def test_a_scripted_model_needs_a_script():
    with pytest.raises(ValueError, match="at least one turn"):
        ScriptedModel([])


def test_a_scripted_model_reports_exhaustion():
    model = ScriptedModel([answer("ok")])
    assert not model.exhausted
    Agent(model, []).run("go")
    assert model.exhausted
    assert model.calls == 1


def test_context_sizes_track_every_call():
    model = ScriptedModel([tool_turn("echo", text="a"), answer("ok")])
    Agent(model, [FunctionTool("echo", lambda text="": text)]).run("go")
    assert len(model.context_sizes) == model.calls == 2
