from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, Optional


# --- Exceptions (public API) ---
class ToolNotFoundError(Exception):
    pass


class ToolExecutionError(Exception):
    pass


class DelegateExecutionError(Exception):
    pass


Hook = Callable[[dict], None]


# --- Implementation (refactored but behavior-preserving) ---
class Agent:
    """Refactored Agent. Public API (handle, handle_async) and observable
    behavior are strictly preserved from the original implementation.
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

    # ----------------------------
    # Validation helpers
    # ----------------------------
    @staticmethod
    def _validate_message(message: dict) -> None:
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

    # ----------------------------
    # Core execution helpers
    # ----------------------------
    def _route_and_exec_sync(self, message: dict) -> dict:
        tool = message["tool"]
        tool_name = tool["name"]
        tool_args = tool["args"]
        use_delegate = bool(message.get("delegate", False))

        # before_route
        self._emit({"event": "before_route", "id": message["id"], "tool": tool_name, "delegate": use_delegate})

        if use_delegate:
            return self._delegate_sync_path(message, tool_name, tool_args)

        return self._local_sync_path(message, tool_name, tool_args)

    def _delegate_sync_path(self, message: dict, tool_name: str, tool_args: dict) -> dict:
        # delegate requested but unavailable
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
            self._emit({"event": "before_execute", "id": message["id"], "tool": tool_name, "delegated": True})
            print(f"[agent] delegating tool execution: id={message['id']} tool={tool_name}")
            result = self._delegate.handle({"id": message["id"], "tool": {"name": tool_name, "args": tool_args}, "delegate": False})
            self._emit({"event": "after_execute", "id": message["id"], "tool": tool_name, "delegated": True})
            return {"id": message["id"], "status": "ok", "tool": tool_name, "data": result["data"], "meta": {"delegated": True}}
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

    def _local_sync_path(self, message: dict, tool_name: str, tool_args: dict) -> dict:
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
                {"event": "on_error", "id": message["id"], "tool": tool_name, "phase": "bad_args", "err": "TypeError"}
            )
            print(f"[agent] tool args error: id={message['id']} tool={tool_name} err=TypeError")
            raise ToolExecutionError("bad args") from e
        except Exception as e:
            self._emit(
                {"event": "on_error", "id": message["id"], "tool": tool_name, "phase": "tool_failed", "err": type(e).__name__}
            )
            print(f"[agent] tool execution error: id={message['id']} tool={tool_name} err={type(e).__name__}")
            raise ToolExecutionError("tool failed") from e

    # ----------------------------
    # Public API (must not change)
    # ----------------------------
    def handle(self, message: dict) -> dict:
        self._validate_message(message)
        return self._route_and_exec_sync(message)

    async def handle_async(self, message: dict) -> dict:
        # Validate first (same messages/errors as sync path)
        self._validate_message(message)

        tool = message["tool"]
        tool_name = tool["name"]
        tool_args = tool["args"]
        use_delegate = bool(message.get("delegate", False))

        # before_route (hook must run synchronously and may raise)
        self._emit({"event": "before_route", "id": message["id"], "tool": tool_name, "delegate": use_delegate})

        if use_delegate:
            # delegate unavailable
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
                self._emit({"event": "before_execute", "id": message["id"], "tool": tool_name, "delegated": True})
                print(f"[agent] delegating tool execution: id={message['id']} tool={tool_name}")
                result = await self._delegate.handle_async(
                    {"id": message["id"], "tool": {"name": tool_name, "args": tool_args}, "delegate": False}
                )
                self._emit({"event": "after_execute", "id": message["id"], "tool": tool_name, "delegated": True})
                return {"id": message["id"], "status": "ok", "tool": tool_name, "data": result["data"], "meta": {"delegated": True}}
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

        # local path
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
            self._emit({"event": "on_error", "id": message["id"], "tool": tool_name, "phase": "bad_args", "err": "TypeError"})
            print(f"[agent] tool args error: id={message['id']} tool={tool_name} err=TypeError")
            raise ToolExecutionError("bad args") from e
        except Exception as e:
            self._emit({"event": "on_error", "id": message["id"], "tool": tool_name, "phase": "tool_failed", "err": type(e).__name__})
            print(f"[agent] tool execution error: id={message['id']} tool={tool_name} err={type(e).__name__}")
            raise ToolExecutionError("tool failed") from e
