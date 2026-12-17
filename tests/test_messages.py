from __future__ import annotations

import pytest

from agent_runtime import Message, ToolCall, estimate_tokens, message_tokens
from agent_runtime.messages import MESSAGE_OVERHEAD_TOKENS, canonical_args, context_tokens


def test_empty_text_costs_nothing():
    assert estimate_tokens("") == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [("a", 1), ("abcd", 1), ("abcde", 2), ("x" * 400, 100), ("x" * 401, 101)],
)
def test_token_estimate_rounds_up(text, expected):
    assert estimate_tokens(text) == expected


def test_token_estimate_is_monotonic():
    sizes = [estimate_tokens("x" * n) for n in range(0, 200)]
    assert sizes == sorted(sizes)


def test_message_tokens_include_framing():
    assert message_tokens(Message("user", "")) == MESSAGE_OVERHEAD_TOKENS


def test_message_tokens_grow_with_tool_calls():
    bare = Message("assistant", "hello")
    with_call = Message("assistant", "hello", (ToolCall("1", "search", {"q": "cats"}),))
    assert message_tokens(with_call) > message_tokens(bare)


def test_context_tokens_sum_the_window():
    window = [Message("user", "a" * 40), Message("assistant", "b" * 40)]
    assert context_tokens(window) == sum(message_tokens(m) for m in window)


def test_canonical_args_ignore_key_order():
    assert canonical_args({"b": 2, "a": 1}) == canonical_args({"a": 1, "b": 2})


def test_canonical_args_distinguish_values():
    assert canonical_args({"a": 1}) != canonical_args({"a": 2})


def test_canonical_args_survive_unserialisable_values():
    assert canonical_args({"when": object()})  # falls back to str, does not raise


def test_tool_call_signature_is_name_plus_args():
    call = ToolCall("1", "search", {"q": "cats"})
    assert call.signature() == ("search", canonical_args({"q": "cats"}))


def test_identical_calls_share_a_signature():
    a = ToolCall("1", "search", {"q": "cats"})
    b = ToolCall("2", "search", {"q": "cats"})
    assert a.signature() == b.signature()


def test_tool_message_requires_a_call_id():
    with pytest.raises(ValueError, match="tool_call_id"):
        Message("tool", "result")


def test_only_assistant_messages_carry_tool_calls():
    with pytest.raises(ValueError, match="assistant"):
        Message("user", "hi", (ToolCall("1", "search", {}),))


def test_wants_tools_reflects_the_calls():
    assert Message("assistant", "", (ToolCall("1", "t", {}),)).wants_tools
    assert not Message("assistant", "text").wants_tools


def test_message_round_trips_through_dict():
    original = Message("assistant", "hi", (ToolCall("1", "search", {"q": "x"}),))
    assert Message.from_dict(original.to_dict()) == original


def test_tool_message_round_trips_with_error_flag():
    original = Message("tool", "nope", tool_call_id="1", is_error=True)
    restored = Message.from_dict(original.to_dict())
    assert restored == original
    assert restored.is_error
