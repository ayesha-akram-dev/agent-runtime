from __future__ import annotations

import pytest

from agent_runtime import Cancellation, FunctionTool, ToolResult
from agent_runtime.errors import ToolExecutionError, ToolNotFound
from agent_runtime.tools import ToolRegistry


def test_a_tool_needs_a_name():
    with pytest.raises(ValueError, match="name"):
        FunctionTool("", lambda: "x")


def test_description_falls_back_to_the_docstring():
    def documented():
        """What this tool does."""
        return "x"

    assert FunctionTool("t", documented).description == "What this tool does."


def test_explicit_description_wins():
    def documented():
        """Docstring."""
        return "x"

    assert FunctionTool("t", documented, "Explicit.").description == "Explicit."


def test_tool_output_is_stringified(echo_tool):
    assert FunctionTool("n", lambda: 42).invoke({}).content == "42"


def test_none_becomes_empty_output():
    assert FunctionTool("n", lambda: None).invoke({}).content == ""


def test_a_tool_may_return_a_tool_result():
    marker = ToolResult("custom", is_error=True)
    assert FunctionTool("n", lambda: marker).invoke({}) is marker


def test_arguments_are_passed_as_keywords(adder_tool):
    assert adder_tool.invoke({"a": 2, "b": 3}).content == "5"


def test_a_raising_tool_becomes_a_tool_execution_error(exploding_tool):
    with pytest.raises(ToolExecutionError) as excinfo:
        exploding_tool.invoke({})
    assert excinfo.value.name == "boom"
    assert isinstance(excinfo.value.cause, RuntimeError)


def test_deadline_is_injected_only_when_declared():
    seen = {}

    def wants_deadline(deadline_remaining=None):
        seen["deadline"] = deadline_remaining
        return "ok"

    FunctionTool("t", wants_deadline).invoke({}, deadline_remaining=1.5)
    assert seen["deadline"] == 1.5


def test_deadline_is_not_injected_into_a_plain_tool():
    # Would raise TypeError if the runtime pushed an undeclared keyword in.
    assert FunctionTool("t", lambda: "ok").invoke({}, deadline_remaining=1.5).content == "ok"


def test_cancel_flag_is_injected_when_declared():
    flag = Cancellation()

    def wants_cancel(cancel=None):
        return "set" if cancel and cancel.is_set() else "clear"

    flag.cancel()
    assert FunctionTool("t", wants_cancel).invoke({}, cancel=flag).content == "set"


def test_tool_length_is_its_output_length():
    assert len(ToolResult("abcd")) == 4


def test_registry_dispatches_by_name(echo_tool):
    registry = ToolRegistry([echo_tool])
    assert registry.invoke("echo", {"text": "hi"}).content == "echo:hi"


def test_registry_rejects_duplicate_names(echo_tool):
    registry = ToolRegistry([echo_tool])
    with pytest.raises(ValueError, match="duplicate"):
        registry.add(echo_tool)


def test_unknown_tool_names_the_known_ones(echo_tool, adder_tool):
    registry = ToolRegistry([echo_tool, adder_tool])
    with pytest.raises(ToolNotFound) as excinfo:
        registry.get("search")
    assert "add" in str(excinfo.value)
    assert "echo" in str(excinfo.value)


def test_unknown_tool_on_an_empty_registry_says_none():
    with pytest.raises(ToolNotFound, match="none"):
        ToolRegistry().get("anything")


def test_registry_reports_membership(echo_tool):
    registry = ToolRegistry([echo_tool])
    assert "echo" in registry
    assert "nope" not in registry
    assert len(registry) == 1
    assert registry.names() == ("echo",)
