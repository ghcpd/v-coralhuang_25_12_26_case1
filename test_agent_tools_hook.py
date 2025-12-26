import asyncio
import pytest

from agent_tools_hook import Agent, ToolNotFoundError, ToolExecutionError, DelegateExecutionError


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


# Comparison tests for behavior equivalence
import sys
from io import StringIO
from agent_tools_hook_origin import Agent as OriginAgent, ToolNotFoundError as OriginToolNotFoundError, ToolExecutionError as OriginToolExecutionError, DelegateExecutionError as OriginDelegateExecutionError


def run_scenario(agent_class, message, is_async=False, hook=None, delegate=None):
    rec = Recorder()
    agent = agent_class(tools={"add": add, "boom": boom, "aadd": aadd}, delegate=delegate, hook=rec if hook is None else hook)
    
    old_stdout = sys.stdout
    sys.stdout = captured_output = StringIO()
    try:
        if is_async:
            import asyncio
            result = asyncio.run(agent.handle_async(message))
        else:
            result = agent.handle(message)
        exception = None
    except Exception as e:
        result = None
        exception = e
    finally:
        sys.stdout = old_stdout
    
    return {
        "result": result,
        "exception": exception,
        "events": rec.events,
        "stdout": captured_output.getvalue()
    }


def assert_equivalent(run1, run2):
    assert run1["result"] == run2["result"]
    if run1["exception"] is None:
        assert run2["exception"] is None
    else:
        assert run2["exception"] is not None
        assert type(run1["exception"]).__name__ == type(run2["exception"]).__name__
        assert str(run1["exception"]) == str(run2["exception"])
        # Check chaining if present
        if hasattr(run1["exception"], '__cause__') and run1["exception"].__cause__ is not None:
            assert run2["exception"].__cause__ is not None
            assert type(run1["exception"].__cause__).__name__ == type(run2["exception"].__cause__).__name__
            assert str(run1["exception"].__cause__) == str(run2["exception"].__cause__)
        else:
            assert run2["exception"].__cause__ is None or run2["exception"].__cause__ is None
    assert run1["events"] == run2["events"]
    assert run1["stdout"] == run2["stdout"]


def test_comparison_successful_local_sync():
    message = {"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}
    run_origin = run_scenario(OriginAgent, message, is_async=False)
    run_refactored = run_scenario(Agent, message, is_async=False)
    assert_equivalent(run_origin, run_refactored)


def test_comparison_successful_local_async():
    message = {"id": "1", "tool": {"name": "aadd", "args": {"a": 2, "b": 5}}, "delegate": False}
    run_origin = run_scenario(OriginAgent, message, is_async=True)
    run_refactored = run_scenario(Agent, message, is_async=True)
    assert_equivalent(run_origin, run_refactored)


def test_comparison_tool_not_found():
    message = {"id": "1", "tool": {"name": "nope", "args": {}}, "delegate": False}
    run_origin = run_scenario(OriginAgent, message, is_async=False)
    run_refactored = run_scenario(Agent, message, is_async=False)
    assert_equivalent(run_origin, run_refactored)


def test_comparison_tool_arg_error():
    message = {"id": "1", "tool": {"name": "add", "args": {"a": 1}}, "delegate": False}
    run_origin = run_scenario(OriginAgent, message, is_async=False)
    run_refactored = run_scenario(Agent, message, is_async=False)
    assert_equivalent(run_origin, run_refactored)


def test_comparison_hook_raising():
    def bad_hook(ev):
        raise RuntimeError("hook died")
    
    message = {"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}
    run_origin = run_scenario(OriginAgent, message, is_async=False, hook=bad_hook)
    run_refactored = run_scenario(Agent, message, is_async=False, hook=bad_hook)
    assert_equivalent(run_origin, run_refactored)


def test_comparison_delegated_with_async_tool_failure():
    async def aboom():
        await asyncio.sleep(0)
        raise RuntimeError("async fail")
    
    rec_child = Recorder()
    child_origin = OriginAgent(tools={"aboom": aboom}, hook=rec_child)
    run_origin = run_scenario(OriginAgent, {"id": "9", "tool": {"name": "aboom", "args": {}}, "delegate": True}, is_async=True, delegate=child_origin)
    
    rec_child_ref = Recorder()
    child_ref = Agent(tools={"aboom": aboom}, hook=rec_child_ref)
    run_refactored = run_scenario(Agent, {"id": "9", "tool": {"name": "aboom", "args": {}}, "delegate": True}, is_async=True, delegate=child_ref)
    
    assert_equivalent(run_origin, run_refactored)
