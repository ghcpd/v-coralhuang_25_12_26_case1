import asyncio
import pytest

import agent_tools_hook as ref
import agent_tools_hook_origin as orig


# shared helpers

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


# Utility to compare sync call behavior

def _run_sync_and_capture(agent_ctor, tools, delegate, hook, message, capfd):
    agent = agent_ctor(tools=tools, delegate=delegate, hook=hook)
    try:
        res = agent.handle(message)
        exc = None
    except Exception as e:
        res = None
        exc = e
    out = capfd.readouterr().out
    return res, exc, out


async def _run_async_and_capture(agent_ctor, tools, delegate, hook, message, capfd):
    agent = agent_ctor(tools=tools, delegate=delegate, hook=hook)
    try:
        res = await agent.handle_async(message)
        exc = None
    except Exception as e:
        res = None
        exc = e
    out = capfd.readouterr().out
    return res, exc, out


# Tests

def test_equivalence_local_success_sync(capfd):
    rec_o = Recorder()
    rec_r = Recorder()

    o_agent_ctor = lambda **kwargs: orig.Agent(**kwargs)
    r_agent_ctor = lambda **kwargs: ref.Agent(**kwargs)

    msg = {"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}

    o_res, o_exc, o_out = _run_sync_and_capture(o_agent_ctor, {"add": add}, None, rec_o, msg, capfd)
    r_res, r_exc, r_out = _run_sync_and_capture(r_agent_ctor, {"add": add}, None, rec_r, msg, capfd)

    assert o_exc is None and r_exc is None
    assert o_res == r_res
    assert o_out == r_out
    assert rec_o.events == rec_r.events


@pytest.mark.asyncio
async def test_equivalence_local_success_async_with_async_tool(capfd):
    rec_o = Recorder()
    rec_r = Recorder()

    o_agent_ctor = lambda **kwargs: orig.Agent(**kwargs)
    r_agent_ctor = lambda **kwargs: ref.Agent(**kwargs)

    msg = {"id": "1", "tool": {"name": "add", "args": {"a": 2, "b": 5}}, "delegate": False}

    o_res, o_exc, o_out = await _run_async_and_capture(o_agent_ctor, {"add": aadd}, None, rec_o, msg, capfd)
    r_res, r_exc, r_out = await _run_async_and_capture(r_agent_ctor, {"add": aadd}, None, rec_r, msg, capfd)

    assert o_exc is None and r_exc is None
    assert o_res == r_res
    assert o_out == r_out
    assert rec_o.events == rec_r.events


def test_equivalence_tool_not_found_sync(capfd):
    rec_o = Recorder()
    rec_r = Recorder()

    o_agent_ctor = lambda **kwargs: orig.Agent(**kwargs)
    r_agent_ctor = lambda **kwargs: ref.Agent(**kwargs)

    msg = {"id": "1", "tool": {"name": "nope", "args": {}}, "delegate": False}

    o_res, o_exc, o_out = _run_sync_and_capture(o_agent_ctor, {}, None, rec_o, msg, capfd)
    r_res, r_exc, r_out = _run_sync_and_capture(r_agent_ctor, {}, None, rec_r, msg, capfd)

    assert isinstance(o_exc, Exception) and isinstance(r_exc, Exception)
    assert type(o_exc) is type(r_exc)
    assert str(o_exc) == str(r_exc)
    assert o_out == r_out
    assert rec_o.events == rec_r.events


def test_equivalence_bad_args_sync(capfd):
    rec_o = Recorder()
    rec_r = Recorder()

    o_agent_ctor = lambda **kwargs: orig.Agent(**kwargs)
    r_agent_ctor = lambda **kwargs: ref.Agent(**kwargs)

    msg = {"id": "1", "tool": {"name": "add", "args": {"a": 1}}, "delegate": False}

    o_res, o_exc, o_out = _run_sync_and_capture(o_agent_ctor, {"add": add}, None, rec_o, msg, capfd)
    r_res, r_exc, r_out = _run_sync_and_capture(r_agent_ctor, {"add": add}, None, rec_r, msg, capfd)

    assert isinstance(o_exc, Exception) and isinstance(r_exc, Exception)
    assert type(o_exc) is type(r_exc)
    assert str(o_exc) == str(r_exc)

    # check chaining: cause should exist and be a TypeError
    assert o_exc.__cause__ is not None and r_exc.__cause__ is not None
    assert type(o_exc.__cause__).__name__ == type(r_exc.__cause__).__name__ == "TypeError"

    assert o_out == r_out
    assert rec_o.events == rec_r.events


@pytest.mark.asyncio
async def test_equivalence_delegate_async_tool_failure(capfd):
    # child with async tool that raises
    rec_parent_o = Recorder()
    rec_parent_r = Recorder()

    child_o = orig.Agent(tools={"boom": aboom}, hook=Recorder())
    child_r = ref.Agent(tools={"boom": aboom}, hook=Recorder())

    parent_o = orig.Agent(tools={}, delegate=child_o, hook=rec_parent_o)
    parent_r = ref.Agent(tools={}, delegate=child_r, hook=rec_parent_r)

    msg = {"id": "d1", "tool": {"name": "boom", "args": {}}, "delegate": True}

    # run origin
    try:
        await parent_o.handle_async(msg)
        o_exc = None
    except Exception as e:
        o_exc = e
    o_out = capfd.readouterr().out

    # run refactor
    try:
        await parent_r.handle_async(msg)
        r_exc = None
    except Exception as e:
        r_exc = e
    r_out = capfd.readouterr().out

    assert isinstance(o_exc, Exception) and isinstance(r_exc, Exception)
    assert type(o_exc) is type(r_exc) is orig.DelegateExecutionError
    assert str(o_exc) == str(r_exc) == "delegate failed"

    # cause should be the child tool exception (RuntimeError)
    assert o_exc.__cause__ is not None and type(o_exc.__cause__).__name__ == "RuntimeError"
    assert r_exc.__cause__ is not None and type(r_exc.__cause__).__name__ == "RuntimeError"

    assert o_out == r_out
    assert rec_parent_o.events == rec_parent_r.events


def test_equivalence_hook_raising_short_circuit(capfd):
    class HookBoom(Exception):
        pass

    def bad_hook(ev: dict):
        raise HookBoom("hook died")

    rec_o = Recorder()
    rec_r = Recorder()

    o_agent = orig.Agent(tools={"add": add}, hook=bad_hook)
    r_agent = ref.Agent(tools={"add": add}, hook=bad_hook)

    # origin
    try:
        o_agent.handle({"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False})
        o_exc = None
    except Exception as e:
        o_exc = e
    o_out = capfd.readouterr().out

    # refactor
    try:
        r_agent.handle({"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False})
        r_exc = None
    except Exception as e:
        r_exc = e
    r_out = capfd.readouterr().out

    assert type(o_exc) is type(r_exc)
    assert str(o_exc) == str(r_exc) == "hook died"

    # no prints
    assert o_out == r_out == ""
