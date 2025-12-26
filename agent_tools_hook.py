from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, Optional


class ToolNotFoundError(Exception):
    pass


class ToolExecutionError(Exception):
    pass


class DelegateExecutionError(Exception):
    pass


Hook = Callable[[dict], None]


class Agent:
    """
    handle() and handle_async() are public API and must not change.
    Behavior MUST remain exactly the same after refactor.
    Hook behavior (events, order, timing, exception passthrough) is part of the contract.
    """

    def __init__(
        self,
        tools: Dict[str, Callable[..., Any]],
        delegate: Optional["Agent"] = None,
        hook: Optional[Hook] = None,
    ):
        self._tools = tools
        self._delegate = delegate
        self._hook = hook

    def _emit(self, event: dict) -> None:
        # Hook exceptions must propagate as-is (no wrapping).
        if self._hook is not None:
            self._hook(event)

    def _validate_message(self, message: dict) -> tuple[str, dict, bool]:
        """
        Validate message structure and extract tool_name, tool_args, use_delegate.
        Raises ValueError if validation fails.
        """
        if "id" not in message:
            raise ValueError("missing id")
        if "tool" not in message:
            raise ValueError("missing tool")
        if not isinstance(message["tool"], dict):
            raise ValueError("tool must be dict")
        tool = message["tool"]
        if "name" not in tool:
            raise ValueError("missing tool.name")
        if "args" not in tool:
            raise ValueError("missing tool.args")
        if not isinstance(tool["args"], dict):
            raise ValueError("tool.args must be dict")

        tool_name = tool["name"]
        tool_args = tool["args"]
        use_delegate = bool(message.get("delegate", False))
        return tool_name, tool_args, use_delegate

    def _execute_delegate(self, message: dict, tool_name: str, tool_args: dict) -> dict:
        """Execute via delegate agent (sync version)."""
        if self._delegate is None:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "delegate_unavailable",
                    "err": "DelegateExecutionError",
                }
            )
            print(f"[agent] delegate requested but unavailable: id={message['id']}")
            raise DelegateExecutionError("delegate unavailable")

        try:
            self._emit(
                {"event": "before_execute", "id": message["id"], "tool": tool_name, "delegated": True}
            )
            print(f"[agent] delegating tool execution: id={message['id']} tool={tool_name}")
            result = self._delegate.handle(
                {"id": message["id"], "tool": {"name": tool_name, "args": tool_args}, "delegate": False}
            )
            self._emit({"event": "after_execute", "id": message["id"], "tool": tool_name, "delegated": True})
            return {
                "id": message["id"],
                "status": "ok",
                "tool": tool_name,
                "data": result["data"],
                "meta": {"delegated": True},
            }
        except Exception as e:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "delegate_failed",
                    "err": type(e).__name__,
                }
            )
            print(f"[agent] delegate failed: id={message['id']} tool={tool_name} err={type(e).__name__}")
            raise DelegateExecutionError("delegate failed") from e

    async def _execute_delegate_async(self, message: dict, tool_name: str, tool_args: dict) -> dict:
        """Execute via delegate agent (async version)."""
        if self._delegate is None:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "delegate_unavailable",
                    "err": "DelegateExecutionError",
                }
            )
            print(f"[agent] delegate requested but unavailable: id={message['id']}")
            raise DelegateExecutionError("delegate unavailable")

        try:
            self._emit(
                {"event": "before_execute", "id": message["id"], "tool": tool_name, "delegated": True}
            )
            print(f"[agent] delegating tool execution: id={message['id']} tool={tool_name}")
            result = await self._delegate.handle_async(
                {"id": message["id"], "tool": {"name": tool_name, "args": tool_args}, "delegate": False}
            )
            self._emit({"event": "after_execute", "id": message["id"], "tool": tool_name, "delegated": True})
            return {
                "id": message["id"],
                "status": "ok",
                "tool": tool_name,
                "data": result["data"],
                "meta": {"delegated": True},
            }
        except Exception as e:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "delegate_failed",
                    "err": type(e).__name__,
                }
            )
            print(f"[agent] delegate failed: id={message['id']} tool={tool_name} err={type(e).__name__}")
            raise DelegateExecutionError("delegate failed") from e

    def _execute_local(self, message: dict, tool_name: str, tool_args: dict) -> dict:
        """Execute tool locally (sync version)."""
        if tool_name not in self._tools:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "tool_not_found",
                    "err": "ToolNotFoundError",
                }
            )
            print(f"[agent] tool not found: id={message['id']} tool={tool_name}")
            raise ToolNotFoundError(tool_name)

        try:
            self._emit({"event": "before_execute", "id": message["id"], "tool": tool_name, "delegated": False})
            print(f"[agent] executing tool: id={message['id']} tool={tool_name}")
            out = self._tools[tool_name](**tool_args)
            self._emit({"event": "after_execute", "id": message["id"], "tool": tool_name, "delegated": False})
            return {"id": message["id"], "status": "ok", "tool": tool_name, "data": out, "meta": {"delegated": False}}
        except TypeError as e:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "bad_args",
                    "err": "TypeError",
                }
            )
            print(f"[agent] tool args error: id={message['id']} tool={tool_name} err=TypeError")
            raise ToolExecutionError("bad args") from e
        except Exception as e:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "tool_failed",
                    "err": type(e).__name__,
                }
            )
            print(f"[agent] tool execution error: id={message['id']} tool={tool_name} err={type(e).__name__}")
            raise ToolExecutionError("tool failed") from e

    async def _execute_local_async(self, message: dict, tool_name: str, tool_args: dict) -> dict:
        """Execute tool locally (async version)."""
        if tool_name not in self._tools:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "tool_not_found",
                    "err": "ToolNotFoundError",
                }
            )
            print(f"[agent] tool not found: id={message['id']} tool={tool_name}")
            raise ToolNotFoundError(tool_name)

        try:
            self._emit({"event": "before_execute", "id": message["id"], "tool": tool_name, "delegated": False})
            print(f"[agent] executing tool: id={message['id']} tool={tool_name}")
            fn = self._tools[tool_name]
            if asyncio.iscoroutinefunction(fn):
                out = await fn(**tool_args)
            else:
                out = fn(**tool_args)
            self._emit({"event": "after_execute", "id": message["id"], "tool": tool_name, "delegated": False})
            return {"id": message["id"], "status": "ok", "tool": tool_name, "data": out, "meta": {"delegated": False}}
        except TypeError as e:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "bad_args",
                    "err": "TypeError",
                }
            )
            print(f"[agent] tool args error: id={message['id']} tool={tool_name} err=TypeError")
            raise ToolExecutionError("bad args") from e
        except Exception as e:
            self._emit(
                {
                    "event": "on_error",
                    "id": message["id"],
                    "tool": tool_name,
                    "phase": "tool_failed",
                    "err": type(e).__name__,
                }
            )
            print(f"[agent] tool execution error: id={message['id']} tool={tool_name} err={type(e).__name__}")
            raise ToolExecutionError("tool failed") from e

    # ----------------------------
    # Public API (must not change)
    # ----------------------------
    def handle(self, message: dict) -> dict:
        # message: {"id": str, "tool": {"name": str, "args": dict}, "delegate": bool}
        tool_name, tool_args, use_delegate = self._validate_message(message)

        # hook: before_route
        self._emit({"event": "before_route", "id": message["id"], "tool": tool_name, "delegate": use_delegate})

        # route: delegate or local
        if use_delegate:
            return self._execute_delegate(message, tool_name, tool_args)
        else:
            return self._execute_local(message, tool_name, tool_args)

    async def handle_async(self, message: dict) -> dict:
        tool_name, tool_args, use_delegate = self._validate_message(message)

        self._emit({"event": "before_route", "id": message["id"], "tool": tool_name, "delegate": use_delegate})

        if use_delegate:
            return await self._execute_delegate_async(message, tool_name, tool_args)
        else:
            return await self._execute_local_async(message, tool_name, tool_args)
