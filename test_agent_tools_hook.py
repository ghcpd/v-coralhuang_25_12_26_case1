import asyncio
import pytest

import agent_tools_hook_origin as origin
import agent_tools_hook as refactor


# Re-use simple helpers from the baseline tests
def add(a: int, b: int) -> int:
    return a + b


def boom() -> None:
    raise RuntimeError("x")


async def aadd(a: int, b: int) -> int:
    await asyncio.sleep(0)
    return a + b


async def aboom() -> None:
    await asyncio.sleep(0)
    raise RuntimeError("x")


class Recorder:
    def __init__(self):
        self.events = []

    def __call__(self, ev: dict):
        self.events.append(ev)


# Utility to compare sync behaviour
def compare_sync(message, origin_agent, ref_agent, capfd):
    origin_exc = ref_exc = None
    origin_out = ref_out = None

    try:
        origin_out = origin_agent.handle(message)
    except Exception as e:
        origin_exc = e
    origin_logs = capfd.readouterr().out

    try:
        ref_out = ref_agent.handle(message)
    except Exception as e:
        ref_exc = e
    ref_logs = capfd.readouterr().out

    return origin_out, ref_out, origin_exc, ref_exc, origin_logs, ref_logs


# Utility to compare async behaviour
async def compare_async(message, origin_agent, ref_agent, capfd):
    origin_exc = ref_exc = None
    origin_out = ref_out = None

    try:
        origin_out = await origin_agent.handle_async(message)
    except Exception as e:
        origin_exc = e
    origin_logs = capfd.readouterr().out

    try:
        ref_out = await ref_agent.handle_async(message)
    except Exception as e:
        ref_exc = e
    ref_logs = capfd.readouterr().out

    return origin_out, ref_out, origin_exc, ref_exc, origin_logs, ref_logs


# -----------------------------
# Comparison tests (mandatory)
# -----------------------------

@pytest.mark.asyncio
async def test_compare_delegated_async_tool_failure(capfd):
    # delegated execution where the delegated tool is async and fails
    rec_o_parent = Recorder()
    rec_o_child = Recorder()
    rec_r_parent = Recorder()
    rec_r_child = Recorder()

    o_child = origin.Agent(tools={"boom": aboom}, hook=rec_o_child)
    o_parent = origin.Agent(tools={"boom": add}, delegate=o_child, hook=rec_o_parent)

    r_child = refactor.Agent(tools={"boom": aboom}, hook=rec_r_child)
    r_parent = refactor.Agent(tools={"boom": add}, delegate=r_child, hook=rec_r_parent)

    msg = {"id": "d1", "tool": {"name": "boom", "args": {}}, "delegate": True}

    o_out, r_out, o_exc, r_exc, o_logs, r_logs = await compare_async(msg, o_parent, r_parent, capfd)

    # both should raise DelegateExecutionError with same message and same chaining
    assert isinstance(o_exc, origin.DelegateExecutionError)
    assert isinstance(r_exc, refactor.DelegateExecutionError)
    assert str(o_exc) == str(r_exc)
    # the child wraps the original RuntimeError in a ToolExecutionError,
    # so the parent's DelegateExecutionError.__cause__ is ToolExecutionError
    assert isinstance(o_exc.__cause__, origin.ToolExecutionError)
    assert isinstance(r_exc.__cause__, refactor.ToolExecutionError)
    assert str(o_exc.__cause__) == str(r_exc.__cause__)
    # and the underlying cause is the original RuntimeError("x")
    assert isinstance(o_exc.__cause__.__cause__, RuntimeError)
    assert isinstance(r_exc.__cause__.__cause__, RuntimeError)
    assert str(o_exc.__cause__.__cause__) == str(r_exc.__cause__.__cause__)

    # events must match exactly (order-sensitive)
    assert rec_o_parent.events == rec_r_parent.events
    assert rec_o_child.events == rec_r_child.events

    # stdout/logs should be identical sequences for origin vs refactor
    assert o_logs == r_logs


def test_compare_hook_raising_short_circuits(capfd):
    # hook raises on first event — must short-circuit without any prints
    class HookBoom(Exception):
        pass

    def bad_hook(ev: dict):
        raise HookBoom("boom")

    o_agent = origin.Agent(tools={"add": add}, hook=bad_hook)
    r_agent = refactor.Agent(tools={"add": add}, hook=bad_hook)

    msg = {"id": "h1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}

    with pytest.raises(HookBoom):
        o_agent.handle(msg)
    out_o = capfd.readouterr().out

    with pytest.raises(HookBoom):
        r_agent.handle(msg)
    out_r = capfd.readouterr().out

    assert out_o == out_r == ""


@pytest.mark.asyncio
async def test_compare_tool_arg_error_and_wrapping(capfd):
    rec_o = Recorder()
    rec_r = Recorder()

    o_agent = origin.Agent(tools={"add": add}, hook=rec_o)
    r_agent = refactor.Agent(tools={"add": add}, hook=rec_r)

    msg = {"id": "a1", "tool": {"name": "add", "args": {"a": 1}}, "delegate": False}

    o_out, r_out, o_exc, r_exc, o_logs, r_logs = compare_sync(msg, o_agent, r_agent, capfd)

    # both should raise ToolExecutionError wrapping a TypeError
    assert isinstance(o_exc, origin.ToolExecutionError)
    assert isinstance(r_exc, refactor.ToolExecutionError)
    assert str(o_exc) == str(r_exc) == "bad args"
    assert isinstance(o_exc.__cause__, TypeError)
    assert isinstance(r_exc.__cause__, TypeError)

    # events and logs must match
    assert rec_o.events == rec_r.events
    assert o_logs == r_logs


def test_compare_tool_not_found(capfd):
    rec_o = Recorder()
    rec_r = Recorder()

    o_agent = origin.Agent(tools={}, hook=rec_o)
    r_agent = refactor.Agent(tools={}, hook=rec_r)

    msg = {"id": "nf1", "tool": {"name": "nope", "args": {}}, "delegate": False}

    o_out, r_out, o_exc, r_exc, o_logs, r_logs = compare_sync(msg, o_agent, r_agent, capfd)

    assert isinstance(o_exc, origin.ToolNotFoundError)
    assert isinstance(r_exc, refactor.ToolNotFoundError)
    assert str(o_exc) == str(r_exc)

    assert rec_o.events == rec_r.events
    assert o_logs == r_logs


@pytest.mark.asyncio
async def test_compare_success_local_sync_and_async(capfd):
    # sync success
    rec_o = Recorder()
    rec_r = Recorder()

    o_agent = origin.Agent(tools={"add": add}, hook=rec_o)
    r_agent = refactor.Agent(tools={"add": add}, hook=rec_r)

    msg_sync = {"id": "s1", "tool": {"name": "add", "args": {"a": 2, "b": 3}}, "delegate": False}

    o_out_sync, r_out_sync, o_exc, r_exc, o_logs_sync, r_logs_sync = compare_sync(msg_sync, o_agent, r_agent, capfd)

    assert o_out_sync == r_out_sync == {"id": "s1", "status": "ok", "tool": "add", "data": 5, "meta": {"delegated": False}}
    assert rec_o.events == rec_r.events
    assert o_logs_sync == r_logs_sync

    # async success with async tool
    rec_o2 = Recorder()
    rec_r2 = Recorder()

    o_agent2 = origin.Agent(tools={"add": aadd}, hook=rec_o2)
    r_agent2 = refactor.Agent(tools={"add": aadd}, hook=rec_r2)

    msg_async = {"id": "s2", "tool": {"name": "add", "args": {"a": 4, "b": 6}}, "delegate": False}

    o_out_async, r_out_async, o_exc2, r_exc2, o_logs_async, r_logs_async = await compare_async(msg_async, o_agent2, r_agent2, capfd)

    assert o_out_async == r_out_async == {"id": "s2", "status": "ok", "tool": "add", "data": 10, "meta": {"delegated": False}}
    assert rec_o2.events == rec_r2.events
    assert o_logs_async == r_logs_async
