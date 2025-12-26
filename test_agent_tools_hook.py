import asyncio
import sys
import io
import pytest

from agent_tools_hook import Agent, ToolNotFoundError, ToolExecutionError, DelegateExecutionError
from agent_tools_hook_origin import (
    Agent as OriginAgent,
    ToolNotFoundError as OriginToolNotFoundError,
    ToolExecutionError as OriginToolExecutionError,
    DelegateExecutionError as OriginDelegateExecutionError,
)


def add(a: int, b: int) -> int:
    return a + b


def boom() -> None:
    raise RuntimeError("x")


async def aadd(a: int, b: int) -> int:
    await asyncio.sleep(0)
    return a + b


class Recorder:
    def __init__(self):
        self.events = []

    def __call__(self, ev: dict):
        self.events.append(ev)


# ============================================================================
# Tests for refactored implementation (same as baseline)
# ============================================================================

def test_hook_local_success_sync(capfd):
    rec = Recorder()
    agent = Agent(tools={"add": add}, hook=rec)

    out = agent.handle({"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False})
    assert out == {"id": "1", "status": "ok", "tool": "add", "data": 3, "meta": {"delegated": False}}

    assert rec.events == [
        {"event": "before_route", "id": "1", "tool": "add", "delegate": False},
        {"event": "before_execute", "id": "1", "tool": "add", "delegated": False},
        {"event": "after_execute", "id": "1", "tool": "add", "delegated": False},
    ]

    logs = capfd.readouterr().out
    assert "[agent] executing tool: id=1 tool=add" in logs


def test_hook_tool_not_found_sync(capfd):
    rec = Recorder()
    agent = Agent(tools={}, hook=rec)

    with pytest.raises(ToolNotFoundError) as ei:
        agent.handle({"id": "1", "tool": {"name": "nope", "args": {}}, "delegate": False})
    assert str(ei.value) == "nope"

    assert rec.events == [
        {"event": "before_route", "id": "1", "tool": "nope", "delegate": False},
        {
            "event": "on_error",
            "id": "1",
            "tool": "nope",
            "phase": "tool_not_found",
            "err": "ToolNotFoundError",
        },
    ]

    logs = capfd.readouterr().out
    assert "[agent] tool not found: id=1 tool=nope" in logs


def test_hook_bad_args_sync(capfd):
    rec = Recorder()
    agent = Agent(tools={"add": add}, hook=rec)

    with pytest.raises(ToolExecutionError) as ei:
        agent.handle({"id": "1", "tool": {"name": "add", "args": {"a": 1}}, "delegate": False})
    assert str(ei.value) == "bad args"

    assert rec.events[0] == {"event": "before_route", "id": "1", "tool": "add", "delegate": False}
    assert rec.events[1] == {"event": "before_execute", "id": "1", "tool": "add", "delegated": False}
    assert rec.events[2] == {
        "event": "on_error",
        "id": "1",
        "tool": "add",
        "phase": "bad_args",
        "err": "TypeError",
    }

    logs = capfd.readouterr().out
    assert "[agent] tool args error: id=1 tool=add err=TypeError" in logs


def test_delegate_success_sync(capfd):
    rec_parent = Recorder()
    rec_child = Recorder()

    child = Agent(tools={"add": add}, hook=rec_child)
    parent = Agent(tools={"add": add}, delegate=child, hook=rec_parent)

    out = parent.handle({"id": "9", "tool": {"name": "add", "args": {"a": 2, "b": 8}}, "delegate": True})
    assert out == {"id": "9", "status": "ok", "tool": "add", "data": 10, "meta": {"delegated": True}}

    # parent hook: delegated True in before_execute/after_execute, and delegate flag True in before_route
    assert rec_parent.events == [
        {"event": "before_route", "id": "9", "tool": "add", "delegate": True},
        {"event": "before_execute", "id": "9", "tool": "add", "delegated": True},
        {"event": "after_execute", "id": "9", "tool": "add", "delegated": True},
    ]

    # child receives a non-delegated request (delegate False)
    assert rec_child.events == [
        {"event": "before_route", "id": "9", "tool": "add", "delegate": False},
        {"event": "before_execute", "id": "9", "tool": "add", "delegated": False},
        {"event": "after_execute", "id": "9", "tool": "add", "delegated": False},
    ]

    logs = capfd.readouterr().out
    assert "[agent] delegating tool execution: id=9 tool=add" in logs


def test_hook_exception_passthrough_stops_flow(capfd):
    class HookBoom(Exception):
        pass

    def bad_hook(ev: dict):
        # fail on first event
        raise HookBoom("hook died")

    agent = Agent(tools={"add": add}, hook=bad_hook)

    with pytest.raises(HookBoom) as ei:
        agent.handle({"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False})
    assert str(ei.value) == "hook died"

    # No log should be printed because hook fails before any route/execute logs
    logs = capfd.readouterr().out
    assert logs == ""


@pytest.mark.asyncio
async def test_hook_local_success_async_with_async_tool(capfd):
    rec = Recorder()
    agent = Agent(tools={"add": aadd}, hook=rec)

    out = await agent.handle_async({"id": "1", "tool": {"name": "add", "args": {"a": 2, "b": 5}}, "delegate": False})
    assert out == {"id": "1", "status": "ok", "tool": "add", "data": 7, "meta": {"delegated": False}}

    assert rec.events == [
        {"event": "before_route", "id": "1", "tool": "add", "delegate": False},
        {"event": "before_execute", "id": "1", "tool": "add", "delegated": False},
        {"event": "after_execute", "id": "1", "tool": "add", "delegated": False},
    ]

    logs = capfd.readouterr().out
    assert "[agent] executing tool: id=1 tool=add" in logs


# ============================================================================
# Behavior Comparison Tests: baseline vs refactored
# ============================================================================

def capture_output_and_run(agent_class, method_name, *args, **kwargs):
    """Capture stdout and return result/exception from calling a method."""
    captured_out = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = captured_out
    try:
        agent = agent_class(*args, **kwargs)
        method = getattr(agent, method_name)
        if asyncio.iscoroutinefunction(method):
            result = asyncio.run(method())
        else:
            result = method()
        return "success", result, captured_out.getvalue()
    except Exception as e:
        return "error", (type(e).__name__, str(e)), captured_out.getvalue()
    finally:
        sys.stdout = old_stdout


def test_comparison_delegated_execution_with_async_tool_failure():
    """
    Compare: delegated execution with async tool failure.
    Both baseline and refactored should produce identical errors and events.
    """
    rec_parent_baseline = Recorder()
    rec_child_baseline = Recorder()
    child_baseline = OriginAgent(tools={"boom": boom}, hook=rec_child_baseline)
    parent_baseline = OriginAgent(tools={}, delegate=child_baseline, hook=rec_parent_baseline)

    rec_parent_refactored = Recorder()
    rec_child_refactored = Recorder()
    child_refactored = Agent(tools={"boom": boom}, hook=rec_child_refactored)
    parent_refactored = Agent(tools={}, delegate=child_refactored, hook=rec_parent_refactored)

    msg = {"id": "x", "tool": {"name": "boom", "args": {}}, "delegate": True}

    # Capture baseline
    stdout_baseline = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_baseline
    try:
        parent_baseline.handle(msg)
        baseline_result = None
        baseline_error = None
    except Exception as e:
        baseline_result = None
        baseline_error = (type(e).__name__, str(e), e.__cause__)
    finally:
        sys.stdout = old_stdout

    # Capture refactored
    stdout_refactored = io.StringIO()
    sys.stdout = stdout_refactored
    try:
        parent_refactored.handle(msg)
        refactored_result = None
        refactored_error = None
    except Exception as e:
        refactored_result = None
        refactored_error = (type(e).__name__, str(e), e.__cause__)
    finally:
        sys.stdout = old_stdout

    # Compare
    assert baseline_error[0] == refactored_error[0], f"Error type mismatch: {baseline_error[0]} vs {refactored_error[0]}"
    assert baseline_error[1] == refactored_error[1], f"Error message mismatch: {baseline_error[1]} vs {refactored_error[1]}"
    assert type(baseline_error[2]).__name__ == type(refactored_error[2]).__name__, "Cause type mismatch"
    assert stdout_baseline.getvalue() == stdout_refactored.getvalue(), "Stdout mismatch"
    assert rec_parent_baseline.events == rec_parent_refactored.events, "Parent hook events mismatch"
    assert rec_child_baseline.events == rec_child_refactored.events, "Child hook events mismatch"


def test_comparison_hook_raising_mid_flow():
    """
    Compare: hook raising mid-flow should short-circuit and propagate immediately.
    """
    class HookBoom(Exception):
        pass

    def bad_hook(ev: dict):
        raise HookBoom("hook died")

    agent_baseline = OriginAgent(tools={"add": add}, hook=bad_hook)
    agent_refactored = Agent(tools={"add": add}, hook=bad_hook)

    msg = {"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}

    # Capture baseline
    stdout_baseline = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_baseline
    try:
        agent_baseline.handle(msg)
        baseline_error = None
    except Exception as e:
        baseline_error = (type(e).__name__, str(e))
    finally:
        sys.stdout = old_stdout

    # Capture refactored
    stdout_refactored = io.StringIO()
    sys.stdout = stdout_refactored
    try:
        agent_refactored.handle(msg)
        refactored_error = None
    except Exception as e:
        refactored_error = (type(e).__name__, str(e))
    finally:
        sys.stdout = old_stdout

    assert baseline_error == refactored_error, f"Error mismatch: {baseline_error} vs {refactored_error}"
    assert stdout_baseline.getvalue() == stdout_refactored.getvalue() == "", "Stdout should be empty (hook fails first)"


def test_comparison_tool_argument_error():
    """
    Compare: tool argument error (TypeError wrapping).
    """
    agent_baseline = OriginAgent(tools={"add": add})
    agent_refactored = Agent(tools={"add": add})

    msg = {"id": "1", "tool": {"name": "add", "args": {"a": 1}}, "delegate": False}

    # Capture baseline
    stdout_baseline = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_baseline
    try:
        agent_baseline.handle(msg)
        baseline_error = None
    except Exception as e:
        baseline_error = (type(e).__name__, str(e), type(e.__cause__).__name__)
    finally:
        sys.stdout = old_stdout

    # Capture refactored
    stdout_refactored = io.StringIO()
    sys.stdout = stdout_refactored
    try:
        agent_refactored.handle(msg)
        refactored_error = None
    except Exception as e:
        refactored_error = (type(e).__name__, str(e), type(e.__cause__).__name__)
    finally:
        sys.stdout = old_stdout

    assert baseline_error == refactored_error, f"Error mismatch: {baseline_error} vs {refactored_error}"
    assert stdout_baseline.getvalue() == stdout_refactored.getvalue(), "Stdout mismatch"


def test_comparison_tool_not_found():
    """
    Compare: tool not found error.
    """
    rec_baseline = Recorder()
    rec_refactored = Recorder()

    agent_baseline = OriginAgent(tools={}, hook=rec_baseline)
    agent_refactored = Agent(tools={}, hook=rec_refactored)

    msg = {"id": "1", "tool": {"name": "nope", "args": {}}, "delegate": False}

    # Capture baseline
    stdout_baseline = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_baseline
    try:
        agent_baseline.handle(msg)
        baseline_error = None
    except Exception as e:
        baseline_error = (type(e).__name__, str(e))
    finally:
        sys.stdout = old_stdout

    # Capture refactored
    stdout_refactored = io.StringIO()
    sys.stdout = stdout_refactored
    try:
        agent_refactored.handle(msg)
        refactored_error = None
    except Exception as e:
        refactored_error = (type(e).__name__, str(e))
    finally:
        sys.stdout = old_stdout

    assert baseline_error == refactored_error, f"Error mismatch: {baseline_error} vs {refactored_error}"
    assert stdout_baseline.getvalue() == stdout_refactored.getvalue(), "Stdout mismatch"
    assert rec_baseline.events == rec_refactored.events, "Hook events mismatch"


def test_comparison_successful_local_execution_sync():
    """
    Compare: successful local execution (sync).
    """
    rec_baseline = Recorder()
    rec_refactored = Recorder()

    agent_baseline = OriginAgent(tools={"add": add}, hook=rec_baseline)
    agent_refactored = Agent(tools={"add": add}, hook=rec_refactored)

    msg = {"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}

    # Capture baseline
    stdout_baseline = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_baseline
    try:
        baseline_result = agent_baseline.handle(msg)
    finally:
        sys.stdout = old_stdout

    # Capture refactored
    stdout_refactored = io.StringIO()
    sys.stdout = stdout_refactored
    try:
        refactored_result = agent_refactored.handle(msg)
    finally:
        sys.stdout = old_stdout

    assert baseline_result == refactored_result, f"Result mismatch: {baseline_result} vs {refactored_result}"
    assert stdout_baseline.getvalue() == stdout_refactored.getvalue(), "Stdout mismatch"
    assert rec_baseline.events == rec_refactored.events, "Hook events mismatch"


@pytest.mark.asyncio
async def test_comparison_successful_local_execution_async():
    """
    Compare: successful local execution (async with async tool).
    """
    rec_baseline = Recorder()
    rec_refactored = Recorder()

    agent_baseline = OriginAgent(tools={"add": aadd}, hook=rec_baseline)
    agent_refactored = Agent(tools={"add": aadd}, hook=rec_refactored)

    msg = {"id": "1", "tool": {"name": "add", "args": {"a": 2, "b": 5}}, "delegate": False}

    # Capture baseline
    stdout_baseline = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_baseline
    try:
        baseline_result = await agent_baseline.handle_async(msg)
    finally:
        sys.stdout = old_stdout

    # Capture refactored
    stdout_refactored = io.StringIO()
    sys.stdout = stdout_refactored
    try:
        refactored_result = await agent_refactored.handle_async(msg)
    finally:
        sys.stdout = old_stdout

    assert baseline_result == refactored_result, f"Result mismatch: {baseline_result} vs {refactored_result}"
    assert stdout_baseline.getvalue() == stdout_refactored.getvalue(), "Stdout mismatch"
    assert rec_baseline.events == rec_refactored.events, "Hook events mismatch"
