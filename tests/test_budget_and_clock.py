from __future__ import annotations

import pytest

from agent_runtime import Budget, Cancellation, ManualClock, StopReason, SystemClock, Usage


def test_default_budget_allows_ten_steps():
    assert Budget().max_steps == 10


@pytest.mark.parametrize("steps", [0, -1])
def test_step_budget_must_be_positive(steps):
    with pytest.raises(ValueError, match="max_steps"):
        Budget(max_steps=steps)


def test_token_budget_must_be_positive_when_set():
    with pytest.raises(ValueError, match="max_tokens"):
        Budget(max_tokens=0)


def test_time_budget_must_be_positive_when_set():
    with pytest.raises(ValueError, match="max_seconds"):
        Budget(max_seconds=0)


def test_unset_ceilings_are_allowed():
    budget = Budget(max_tokens=None, max_seconds=None)
    assert budget.max_tokens is None
    assert budget.max_seconds is None


def test_with_steps_returns_a_copy():
    original = Budget(max_steps=3, max_tokens=100)
    changed = original.with_steps(7)
    assert original.max_steps == 3
    assert changed.max_steps == 7
    assert changed.max_tokens == 100


def test_only_final_answer_counts_as_success():
    successes = [r for r in StopReason if r.is_success]
    assert successes == [StopReason.FINAL_ANSWER]


@pytest.mark.parametrize(
    "reason",
    [StopReason.STEP_LIMIT, StopReason.TOKEN_LIMIT, StopReason.DEADLINE],
)
def test_ceilings_are_exhaustion(reason):
    assert reason.is_exhaustion


@pytest.mark.parametrize(
    "reason",
    [StopReason.FINAL_ANSWER, StopReason.LOOP_DETECTED, StopReason.CANCELLED, StopReason.TOOL_ERROR],
)
def test_other_endings_are_not_exhaustion(reason):
    assert not reason.is_exhaustion


def test_usage_totals_tokens():
    usage = Usage()
    usage.add_model_call(10, 5)
    usage.add_model_call(20, 1)
    assert usage.prompt_tokens == 30
    assert usage.completion_tokens == 6
    assert usage.total_tokens == 36


def test_usage_round_trips():
    usage = Usage(steps=2, prompt_tokens=10, completion_tokens=4, tool_calls=3, tool_errors=1)
    assert Usage.from_dict(usage.to_dict()) == usage


def test_usage_dict_exposes_the_total():
    assert Usage(prompt_tokens=7, completion_tokens=3).to_dict()["total_tokens"] == 10


def test_manual_clock_starts_where_it_is_told():
    assert ManualClock(5.0).now() == 5.0


def test_manual_clock_advances():
    clock = ManualClock()
    clock.advance(1.5)
    clock.advance(0.5)
    assert clock.now() == 2.0


def test_a_clock_cannot_move_backwards():
    with pytest.raises(ValueError, match="backwards"):
        ManualClock().advance(-1)


def test_manual_sleep_is_instant_but_moves_time():
    clock = ManualClock()
    clock.sleep(3)
    assert clock.now() == 3


def test_system_clock_is_monotonic():
    clock = SystemClock()
    first = clock.now()
    second = clock.now()
    assert second >= first


def test_cancellation_starts_clear():
    flag = Cancellation()
    assert not flag.is_set()
    assert not flag
    assert flag.reason is None


def test_cancellation_records_a_reason():
    flag = Cancellation()
    flag.cancel("user hit stop")
    assert flag.is_set()
    assert bool(flag)
    assert flag.reason == "user hit stop"
