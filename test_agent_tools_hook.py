import asyncio
import contextlib
import io
import pytest

import agent_tools_hook as refactored
import agent_tools_hook_origin as origin


# --- shared helpers / fixtures used across comparison tests ---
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


def _capture_sync_call(agent, message, recorder):
    buf = io.StringIO()
    out = None
    exc = None
    with contextlib.redirect_stdout(buf):
        try:
            out = agent.handle(message)
        except Exception as e:
            exc = e
    return out, exc, buf.getvalue(), list(getattr(recorder, "events", []))


async def _capture_async_call(agent, message, recorder):
    buf = io.StringIO()
    out = None
    exc = None
    with contextlib.redirect_stdout(buf):
        try:
            out = await agent.handle_async(message)
        except Exception as e:
            exc = e
    return out, exc, buf.getvalue(), list(getattr(recorder, "events", []))


# --- behavior equivalence tests (origin vs refactored) ---

def _assert_equivalent_sync(message, tools, delegate=None):
    rec_o = Recorder()
    rec_r = Recorder()

    orig_agent = origin.Agent(tools=tools, delegate=delegate, hook=rec_o)
    ref_agent = refactored.Agent(tools=tools, delegate=delegate, hook=rec_r)

    o_out, o_exc, o_stdout, o_events = _capture_sync_call(orig_agent, message, rec_o)
    r_out, r_exc, r_stdout, r_events = _capture_sync_call(ref_agent, message, rec_r)

    assert o_stdout == r_stdout
    assert o_events == r_events
    assert (o_out == r_out) or (o_out is None and r_out is None)

    # exceptions: same *kind* (class name), message, and chaining
    if o_exc is None and r_exc is None:
        return
    # class *identity* will differ because the baseline and refactor define exception
    # classes in different modules; compare by name + message instead.
    assert type(o_exc).__name__ == type(r_exc).__name__
    assert str(o_exc) == str(r_exc)
    # causes must be present/absent in both implementations
    assert (o_exc.__cause__ is None) == (r_exc.__cause__ is None)
    if o_exc.__cause__ is not None:
        assert type(o_exc.__cause__).__name__ == type(r_exc.__cause__).__name__
        assert str(o_exc.__cause__) == str(r_exc.__cause__)


async def _assert_equivalent_async(message, tools, delegate=None):
    rec_o = Recorder()
    rec_r = Recorder()

    orig_agent = origin.Agent(tools=tools, delegate=delegate, hook=rec_o)
    ref_agent = refactored.Agent(tools=tools, delegate=delegate, hook=rec_r)

    o_out, o_exc, o_stdout, o_events = await _capture_async_call(orig_agent, message, rec_o)
    r_out, r_exc, r_stdout, r_events = await _capture_async_call(ref_agent, message, rec_r)

    assert o_stdout == r_stdout
    assert o_events == r_events
    assert (o_out == r_out) or (o_out is None and r_out is None)

    if o_exc is None and r_exc is None:
        return
    assert type(o_exc).__name__ == type(r_exc).__name__
    assert str(o_exc) == str(r_exc)
    assert (o_exc.__cause__ is None) == (r_exc.__cause__ is None)
    if o_exc.__cause__ is not None:
        assert type(o_exc.__cause__).__name__ == type(r_exc.__cause__).__name__
        assert str(o_exc.__cause__) == str(r_exc.__cause__)


# 1) successful local execution (sync)
def test_equivalence_local_success_sync():
    _assert_equivalent_sync(
        {"id": "s1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False},
        tools={"add": add},
    )


# 2) successful local execution (async tool)
@pytest.mark.asyncio
async def test_equivalence_local_success_async_tool():
    await _assert_equivalent_async(
        {"id": "a1", "tool": {"name": "add", "args": {"a": 2, "b": 5}}, "delegate": False},
        tools={"add": aadd},
    )


# 3) tool not found
def test_equivalence_tool_not_found_sync():
    _assert_equivalent_sync(
        {"id": "nf", "tool": {"name": "nope", "args": {}}, "delegate": False},
        tools={},
    )


# 4) bad args (TypeError -> wrapped ToolExecutionError)
def test_equivalence_bad_args_sync():
    _assert_equivalent_sync(
        {"id": "ba", "tool": {"name": "add", "args": {"a": 1}}, "delegate": False},
        tools={"add": add},
    )


# 5) delegated execution with async tool failure
@pytest.mark.asyncio
async def test_equivalence_delegate_async_tool_failure():
    # child uses an async tool that raises
    async def afail():
        await asyncio.sleep(0)
        raise RuntimeError("child-bang")

    child = origin.Agent(tools={"boom": afail}, hook=lambda e: None)
    child_r = refactored.Agent(tools={"boom": afail}, hook=lambda e: None)

    msg = {"id": "d1", "tool": {"name": "boom", "args": {}}, "delegate": True}

    # run origin
    o_rec = Recorder()
    r_rec = Recorder()
    orig_agent = origin.Agent(tools={}, delegate=child, hook=o_rec)
    ref_agent = refactored.Agent(tools={}, delegate=child_r, hook=r_rec)

    o_out, o_exc, o_stdout, o_events = await _capture_async_call(orig_agent, msg, o_rec)
    r_out, r_exc, r_stdout, r_events = await _capture_async_call(ref_agent, msg, r_rec)

    assert o_stdout == r_stdout
    assert o_events == r_events
    assert type(o_exc).__name__ == type(r_exc).__name__
    assert str(o_exc) == str(r_exc)
    assert type(o_exc.__cause__).__name__ == type(r_exc.__cause__).__name__
    assert str(o_exc.__cause__) == str(r_exc.__cause__)


# 6) hook raising mid-flow (short-circuit)
def test_equivalence_hook_raises_short_circuits():
    class HookBoom(Exception):
        pass

    def bad_hook(ev: dict):
        raise HookBoom("boom-hook")

    _assert_equivalent_sync(
        {"id": "h1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False},
        tools={"add": add},
    )

    # also assert hook actually short-circuits (behavior identical)
    o_rec = Recorder()
    r_rec = Recorder()
    orig_agent = origin.Agent(tools={"add": add}, hook=bad_hook)
    ref_agent = refactored.Agent(tools={"add": add}, hook=bad_hook)

    o_out, o_exc, o_stdout, o_events = _capture_sync_call(orig_agent, {"id": "h2", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}, o_rec)
    r_out, r_exc, r_stdout, r_events = _capture_sync_call(ref_agent, {"id": "h2", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False}, r_rec)

    assert type(o_exc) is type(r_exc)
    assert str(o_exc) == str(r_exc)
    assert o_stdout == r_stdout == ""
    assert o_events == r_events


# additional smoke: ensure refactored passes the original public test vectors
def test_refactor_passes_original_sync_vectors(capfd):
    rec = Recorder()
    agent = refactored.Agent(tools={"add": add}, hook=rec)

    out = agent.handle({"id": "1", "tool": {"name": "add", "args": {"a": 1, "b": 2}}, "delegate": False})
    assert out == {"id": "1", "status": "ok", "tool": "add", "data": 3, "meta": {"delegated": False}}
    assert rec.events == [
        {"event": "before_route", "id": "1", "tool": "add", "delegate": False},
        {"event": "before_execute", "id": "1", "tool": "add", "delegated": False},
        {"event": "after_execute", "id": "1", "tool": "add", "delegated": False},
    ]
    logs = capfd.readouterr().out
    assert "[agent] executing tool: id=1 tool=add" in logs
